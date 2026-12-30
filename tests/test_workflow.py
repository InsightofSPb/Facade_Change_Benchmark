"""One CLI across stages; preserve scientific results and legacy exit behavior."""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from facade_change import cli, workflow
from facade_change.io import read_json


ROOT = Path(__file__).resolve().parents[1]


class ExtensionDownloadTests(unittest.TestCase):
    def setUp(self):
        self.cd = importlib.import_module(workflow.COMMANDS["benchmark"]["cd-all"].module)
        self.ext = self.cd.extensions
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "fixture.pth"
        self.part = self.root / "fixture.pth.part"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("fixture/data.pkl", b"fixture")
        self.data = buf.getvalue()
        self.weight = self.ext.Weight(self.path.name, None, len(self.data), hashlib.sha256(self.data).hexdigest())
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.urlopen = stack.enter_context(patch.object(self.ext.urllib.request, "urlopen"))

    def response(self, start=0):
        response = io.BytesIO(self.data[start:])
        response.status = 206 if start else 200
        response.headers = {"Content-Length": str(len(self.data) - start)}
        if start:
            response.headers["Content-Range"] = f"bytes {start}-{len(self.data) - 1}/{len(self.data)}"
        return response

    def test_timeout_switches_hosts_and_continues_from_last_byte(self):
        stalled = self.response()
        stalled.read1 = Mock(side_effect=[self.data[:17], socket.timeout("idle")])
        self.urlopen.side_effect = [stalled, self.response(17)]
        self.ext._download(self.weight, self.path)
        first, second = self.urlopen.call_args_list
        self.assertLessEqual(first.kwargs["timeout"], 20)
        self.assertNotEqual(first.args[0].host, second.args[0].host)
        self.assertEqual(second.args[0].get_header("Range"), "bytes=17-")
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.part.exists())

    def test_stalled_first_byte_and_short_response_do_not_lose_progress(self):
        stalled = self.response()
        stalled.read1 = Mock(side_effect=socket.timeout("idle"))
        truncated = self.response()
        truncated.read1 = Mock(side_effect=[self.data[:11], b""])
        self.urlopen.side_effect = [stalled, truncated, self.response(11)]
        self.ext._download(self.weight, self.path)
        self.assertIsNone(self.urlopen.call_args_list[1].args[0].get_header("Range"))
        self.assertEqual(self.urlopen.call_args.args[0].get_header("Range"), "bytes=11-")
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_setup_restarts_after_interrupt_and_reuses_verified_file(self):
        args = ["workflow", "benchmark", "cd-all", "--root", str(self.root), "--setup-extensions"]
        (self.root / "model.py").write_text("# source", encoding="utf-8")
        interrupted = self.response()
        interrupted.read1 = Mock(side_effect=[self.data[:7], KeyboardInterrupt])
        self.urlopen.side_effect = [interrupted, self.response(7)]
        with patch.object(self.cd, "DRIVE", self.root), patch.object(self.ext, "_checkout", return_value=self.root), \
                patch.dict(self.ext.WEIGHTS, {"dinomaly2_b": self.weight}, clear=True):
            with self.assertRaises(KeyboardInterrupt):
                cli.main(args)
            self.assertFalse(self.ext.index_path(self.root).exists())
            self.assertFalse(list(self.root.rglob(self.path.name)))
            self.assertEqual(cli.main(args), 0)
            self.assertEqual(self.urlopen.call_args.args[0].get_header("Range"), "bytes=7-")
            self.assertEqual(cli.main(args), 0)
            self.assertEqual(self.urlopen.call_count, 2)
            entry = read_json(self.ext.index_path(self.root))["dinomaly2_b"]
            self.assertEqual(entry["checkpoint_sha256"], self.weight.sha256)
            self.ext.verify(entry)

    def test_bad_range_never_appends_or_publishes_partial_file(self):
        self.part.write_bytes(self.data[:8])
        self.urlopen.side_effect = lambda *a, **kw: self.response(7)
        with self.assertRaisesRegex(RuntimeError, "--setup-extensions"):
            self.ext._download(self.weight, self.path)
        self.assertEqual(self.urlopen.call_count, 4)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.part.read_bytes(), self.data[:8])

    def test_full_response_to_range_restarts_without_appending(self):
        self.part.write_bytes(self.data[:5])
        self.urlopen.side_effect = [self.response()]
        self.ext._download(self.weight, self.path)
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_incorrect_hash_discards_bad_prefix_before_retry(self):
        self.part.write_bytes(b"bad")
        self.urlopen.side_effect = [self.response(3), self.response()]
        self.ext._download(self.weight, self.path)
        self.assertIsNone(self.urlopen.call_args.args[0].get_header("Range"))
        self.assertEqual(self.path.read_bytes(), self.data)


class SegSourceTests(unittest.TestCase):
    def setUp(self):
        self.seg = importlib.import_module(workflow.COMMANDS["benchmark"]["seg-all"].module)
        self.settings = self.seg.settings
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_seg_full_ignores_short_cd_weights_and_reuses_full_weights(self):
        seg = self.seg
        shared = self.root / "pipeline_full/cd/training/shared"
        aug = shared / "augmentations"
        aug.mkdir(parents=True)
        (aug / "run.json").write_text("{}")
        (shared / seg.base.INPUTS).write_text(json.dumps({"shared/augmentations": seg.sha256(aug / "run.json")}))
        smoke = shared.parents[1] / seg.base.EPOCH_DIR / "training/shared/dino_linear"
        smoke.mkdir(parents=True)
        (smoke / "run.json").write_text('{"status":"completed_smoke"}')
        config = {"segmenters": {"lposs_stock": {}}}
        args = argparse.Namespace(smoke=False, estimate=False, resume_from=None, methods_config=None,
                                  setup_mask2former=False)
        options = dict(worker_python="python", source_root="src", checkpoint_path="weights")
        with patch.object(seg.cd, "config_sources"), patch.object(seg.cd, "options_for", return_value=options), \
                patch.object(seg, "verify_fit", return_value={"epochs": 20}):
            for mode in ("full", "estimate", "shared"):
                out = self.root / mode
                out.mkdir()
                timer, fits = Mock(epochs=20), {}
                args.estimate = mode == "estimate"
                if mode == "shared":
                    folder = shared / "dino_linear"
                    folder.mkdir()
                    (folder / "run.json").write_text('{"status":"completed_exploratory"}')
                seg.prepare_heads(self.root, Mock(), out, config, ["dino_linear"], args, fits, timer=timer)
                self.assertEqual(fits["dino_linear"]["reused"], mode == "shared")
                if mode == "shared":
                    timer.train.assert_not_called()
                else:
                    cmd = timer.train.call_args.args[2]
                    self.assertNotIn("--smoke", cmd)
                    self.assertEqual("--timing-sample" in cmd, args.estimate)
                    self.assertEqual(cmd[cmd.index("--epochs") + 1], "20")

    def test_external_sources_bpe_and_weight_reuse(self):
        data = Mock(categories=[dict(id=1, name="CRACK")])
        directory = self.root / "weights"
        directory.mkdir()
        for name in ("dino_vitbase8_pretrain.pth", "ViT-B-16.pt", "yoloe-v8l-seg.pt",
                     "mobileclip_blt.pt", "sam2.1_hiera_large.pt", "sam3.pt"):
            (directory / name).write_bytes(b"fixture")

        def checkout(path, repo, revision, marker, explicit):
            folder = self.root / repo
            if repo.endswith("/sam3"):
                bpe = folder / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
                bpe.parent.mkdir(parents=True)
                bpe.touch()
            return str(folder)

        with patch.object(self.seg.cd, "DRIVE", self.root), patch.object(Path, "home", return_value=self.root), \
                patch.object(self.settings, "DINO_B8", hashlib.sha256(b"fixture").hexdigest()), \
                patch.object(self.settings, "pinned_source", side_effect=checkout) as fetch, \
                patch.object(self.settings, "choose_workers", return_value=[]):
            config = self.settings.resolve(self.root, data, None)
            self.settings.setup_sources(config, self.seg.METHODS, self.seg.s1)
        self.assertEqual(fetch.call_count, 5)
        sam = config["segmenters"]["sam3"]
        variant = config["rns_variants"]["sam3"]
        self.assertEqual(variant["sam3_bpe"], sam["bpe_path"])
        self.assertEqual(variant["sam3_root"], sam["source_root"])
        self.assertEqual(variant["sam_checkpoint"], str(directory / "sam3.pt"))
        self.assertEqual(variant["source_root"], config["segmenters"]["rns"]["source_root"])

    def test_sam_and_rns_share_modern_worker_without_changing_lposs(self):
        workers = importlib.import_module("facade_change.2026-12-29_seg_workers")
        versions = dict(cuda="11.8", numpy="1.26.4", torch="2.6", sam3=True, sdpa=True, found=[])
        legacy = dict(versions, cuda="11.3", torch="1.12", sam3=False, sdpa=False)
        paths = {name: dict(worker_python="/lposs/python")
                 for name in ("gla_clip", "yoloe", "sam3", "rns_patch", "rns_sam21", "rns_sam3")}
        jobs = [(name, spec, False, set()) for name, spec in paths.items()]

        def versions_for(path):
            return versions if "scd_bench" in str(path) else legacy

        with patch.object(Path, "is_file", return_value=True), \
                patch.object(workers, "snapshot", side_effect=versions_for), \
                patch.object(workers, "overlay", side_effect=["/private/clip", "/private/sam"]) as install, \
                patch.object(workers, "gla_worker", return_value="/private/gla") as gla, \
                patch.object(workers, "verify") as verify:
            self.assertEqual(workers.prepare(jobs, self.seg.cd), [])
        gla.assert_called_once_with("/private/clip", Path("/lposs/python"), legacy, self.seg.cd)
        self.assertEqual(verify.call_count, len(jobs))
        self.assertEqual(install.call_count, 2)
        self.assertTrue({"ipdb", "openpyxl", "clip"} <= install.call_args_list[0].args[2])
        self.assertTrue({"faiss-gpu", "einops", "cv2", "iopath"} <= install.call_args_list[1].args[2])
        self.assertIn("scd_bench", str(install.call_args_list[1].args[0]))
        for name, spec in paths.items():
            expected = {"gla_clip": "/private/gla", "yoloe": "/private/clip"}
            self.assertEqual(spec["worker_python"], expected.get(name, "/private/sam"))

    def test_gla_checks_structures_and_reuses_compatible_installation(self):
        workers = importlib.import_module("facade_change.2026-12-29_seg_workers")
        base = Path("/lposs/bin/python")
        info = dict(cuda="11.3", torch="1.12.1", python="3.9.23")
        url = workers.mmcv_wheel(info)
        self.assertIn("/cu113/torch1.12.0/mmcv-2.1.0-cp39-cp39-manylinux1_x86_64.whl#sha256=", url)
        with patch.object(workers, "run") as probe, patch.object(workers, "overlay", return_value="new") as install:
            self.assertEqual(workers.gla_worker("shared", base, info, self.seg.cd), "shared")
            self.assertIn("from mmseg.structures import SegDataSample", probe.call_args.args[2])
            install.assert_not_called()
            probe.side_effect = ValueError("No module named 'mmseg.structures'")
            self.assertEqual(workers.gla_worker("shared", base, info, self.seg.cd), "new")
            self.assertEqual(install.call_args.kwargs, {"gla_parent": "shared"})

    def test_gla_legacy_import_is_scoped_to_the_pinned_helper(self):
        from types import ModuleType

        gla = self.seg.s1.adapters.gla_clip
        path = self.root / "myutils.py"
        source = b"from torch.backends.cuda import sdp_kernel\n"
        path.write_bytes(source)
        torch = ModuleType("torch")
        torch.backends = ModuleType("torch.backends")
        torch.backends.cuda = ModuleType("torch.backends.cuda")
        modules = {m.__name__: m for m in (torch, torch.backends, torch.backends.cuda)}
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(self.root), *sys.path]), \
                patch.object(gla, "MYUTILS_SHA256", hashlib.sha256(source).hexdigest()):
            sys.modules.pop("myutils", None)
            gla.prepare_myutils(self.root)
            self.assertFalse(hasattr(sys.modules.pop("myutils"), "sdp_kernel"))
            self.assertFalse(hasattr(torch.backends.cuda, "sdp_kernel"))
            path.write_bytes(source + b"sdp_kernel()\n")
            with self.assertRaisesRegex(ImportError, "pinned"):
                gla.prepare_myutils(self.root)
            self.assertFalse(hasattr(torch.backends.cuda, "sdp_kernel"))

    def test_faiss_matches_cuda_and_numpy_or_stops(self):
        workers = importlib.import_module("facade_change.2026-12-29_seg_workers")
        self.assertEqual(workers.faiss_wheel(dict(cuda="11.8", numpy="1.26.4")), "faiss-gpu-cu11==1.12.0")
        self.assertEqual(workers.faiss_wheel(dict(cuda="12.4", numpy="2.0.2")), "faiss-gpu-cu12==1.13.2")
        with self.assertRaises(ValueError):
            workers.faiss_wheel(dict(cuda="11.3", numpy="1.26.4"))

    def test_worker_packages_opt_in_and_explicit_base(self):
        workers = importlib.import_module("facade_change.2026-12-29_seg_workers")
        spec = dict(worker_python=sys.executable)
        jobs = [("sam3", spec, True, set())]
        old = dict(cuda="11.3", sdpa=False, sam3=False)
        with patch.object(workers, "snapshot", return_value=old) as inspect, \
                patch.object(workers, "overlay") as install:
            self.assertIn("SDPA", workers.prepare(jobs, self.seg.cd)[0])
            inspect.assert_called_once_with(Path(sys.executable))
            install.assert_not_called()
        with patch.object(self.seg, "execute") as execute, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                self.seg.main(["--clip-test", "val", "--setup-workers"])
            self.assertEqual(caught.exception.code, 2)
            execute.assert_not_called()

    def test_explicit_worker_and_checkout_are_not_replaced(self):
        cfg = {"worker_python": "/explicit/python"}
        with patch.object(self.settings, "worker_modules", return_value=set()) as probe:
            errors = self.settings.choose_workers([("sam3", cfg, True, {"iopath"})])
        self.assertIn("iopath", errors[0])
        probe.assert_called_once()
        with self.assertRaises(ValueError):
            self.settings.pinned_source(self.root, "facebookresearch/sam3", "abc", "sam3/model_builder.py",
                                        explicit=True)

    def test_auto_worker_falls_back_only_for_missing_dependencies(self):
        basic = {"torch", "torchvision", "numpy", "cv2", "PIL", "tqdm"}
        first = {"worker_python": "/first/python"}
        second = dict(first)
        jobs = [("a", first, False, {"torch"}), ("b", second, False, {"iopath"})]
        with patch.object(self.settings, "worker_modules", side_effect=[basic, basic | {"iopath"}]) as probe:
            self.assertEqual(self.settings.choose_workers(jobs), [])
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(first["worker_python"], "/first/python")
        self.assertEqual(second["worker_python"], sys.executable)

    def test_missing_dependencies_stop_before_fit_or_run_creation(self):
        out = self.root / "2026-12-29-smoke"
        image = {"image_id": "319", "width": 100, "height": 50}
        args = argparse.Namespace(image_id="319", config=None, setup_sources=True, setup_workers=False,
                                  yoloe_scan=False)
        with patch.object(self.seg, "PreparedData"), patch.object(self.seg, "image_for", return_value=image), \
                patch.object(self.settings, "resolve"), patch.object(self.seg, "prepare_heads") as fit, \
                patch.object(self.settings, "setup_sources", side_effect=ValueError("missing worker")):
            with self.assertRaisesRegex(ValueError, "missing worker"):
                self.seg.execute(self.root, out, self.seg.METHODS, args)
        self.assertFalse(out.exists())
        fit.assert_not_called()

    def test_yoloe_scan_uses_configured_threshold_and_all_val_images(self):
        import numpy as np

        s1 = self.seg.s1
        data = Mock(metadata={}, images={i: dict(image_id=i) for i in [3, 1, 2]})
        data.image_ids.return_value = [3, 1, 2]
        data.load_image.return_value = (np.zeros((4, 4, 3), np.uint8),)
        checked = dict(files={}, sources={}, implementation_version="test", config={"kind": "yoloe"})
        check = dict(status="resources_checked", detector=dict(confidence=.5, preflight=checked),
                     vocabulary=[dict(name="A", prompts=["a"])], head=[dict(name="A", category_id=17, channel=0)],
                     policy=s1.refinement_policy(2, source="yoloe"))

        def detect(scores):
            det = np.array([[0, 0, 3, 3, s, 0] for s in scores], np.float32).reshape(-1, 6)
            return dict(detections=det), dict(method_metadata=dict(provenance=checked, rgb_sha256="fixture"))

        with patch.object(s1.remote, "SemanticPool") as pool:
            worker = pool.return_value.__enter__.return_value
            worker.detect_boxes.side_effect = [detect([]), detect([.5, .8, .7]), detect([.95])]
            run = {}
            self.assertEqual(self.seg.scan_yoloe(data, self.root, check, run), 2)
            data.image_ids.assert_called_once_with("val")
            self.assertEqual(worker.detect_boxes.call_count, 3)
            pool.assert_called_once()
            report = read_json(self.root / f"{self.seg.YOLOE_SCAN}.json")
            self.assertEqual([r["selected"] for r in report["detections"]], [0, 2, 1])
            self.assertEqual(report["thresholds"][-1], dict(images=2, confidence=.5, proposals=4))
            self.assertEqual(report["classes"][0]["selected"], 3)
            worker.detect_boxes.side_effect = [detect([.3]), detect([]), detect([.49])]
            self.assertIsNone(self.seg.scan_yoloe(data, self.root, check, run))
            self.assertEqual(run["yoloe_scan"]["images_with_boxes"], 0)
            self.assertEqual(run["yoloe_scan"]["images_with_candidates"], 2)

    def test_resume_reuses_verified_support_after_interrupted_smoke(self):
        support = self.root / "2026-12-29-yoloe-train.json"
        support.write_bytes(b"{}")
        previous = dict(path=str(support), sha256=self.seg.sha256(support))
        (self.root / self.seg.CONFIG).write_text(json.dumps({"selection": {"yoloe_visual_support": previous}}))
        args = argparse.Namespace(resume_from=self.root, yoloe_visual_support=None, rns_support=None)
        self.seg.resume_support(args, self.seg.METHODS)
        self.assertEqual(args.yoloe_visual_support, support)
        args.yoloe_visual_support = None
        support.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            self.seg.resume_support(args, self.seg.METHODS)


class WorkflowCLITests(unittest.TestCase):
    def test_wsl_output_keeps_smoke_and_inputs_local_and_locks_full_on_drive(self):
        gate = importlib.import_module("facade_change.2026-12-29_cd_scope")
        store = gate.storage
        with tempfile.TemporaryDirectory() as tmp, patch.object(store.platform, "release", return_value="microsoft"), \
                patch.object(Path, "home", return_value=Path(tmp)), patch.object(store, "DRIVE", Path(tmp) / "d"):
            source = Path(tmp) / "Facade_Change_Benchmark/pipeline_full"
            local = source / "cd" / gate.DEV
            (local / "2026-12-28-smoke-epoch").mkdir(parents=True)
            small = source.with_name("pipeline_full_tests")
            self.assertEqual(gate.development(small), small / "cd" / gate.DEV)
            with self.assertRaisesRegex(ValueError, "не подключён"):
                gate.development(source, writing=True)
            store.DRIVE.mkdir()
            with patch.object(Path, "is_mount", return_value=True):
                dev = gate.development(source, writing=True)
                self.assertEqual(dev, store.DRIVE / "FacadeResults/pipeline_full/cd" / gate.DEV)
                store.check_output(dev)
                self.assertFalse(dev.exists())
                store.check_output(dev, probe=True)
                self.assertEqual(list(dev.iterdir()), [])
                (dev / gate.LOCK).write_text(json.dumps(dict(parts=["train", "val"], files={})))
                self.assertEqual(gate.locked(source)[1].parent, dev.parent)
                (local / "2026-12-28-pipeline.json").touch()
                with self.assertRaisesRegex(ValueError, "прежний полный"):
                    gate.development(source, writing=True)

    def test_cd_history_reuses_full_token_cache_without_dino_config(self):
        task = importlib.import_module(workflow.COMMANDS["train"]["cd-history"].module)
        with tempfile.TemporaryDirectory() as tmp, patch.object(task.cd, "run_history") as launch:
            out = Path(tmp) / "cd"
            features = out / "features"
            (features / "report").mkdir(parents=True)
            crops = out.parent / "crops"
            crops.mkdir()
            task.cd.write_json(crops / "manifest.json", {"tracks": [
                dict(track_id="a", distinct_years=3, split="train"), dict(track_id="b", distinct_years=2, split="val")]})
            index = dict(report="report", sequences=[dict(track_id="a")],
                         history_manifest_sha256=task.sha256(crops / "manifest.json"),
                         encoder=dict(backbone="dinov2_vits14", weights_frozen=True, save_patch_tokens=True))
            for tokens in (True, False):
                index["encoder"]["save_patch_tokens"] = tokens
                task.cd.write_json(features / "index.json", index)
                task.cd.write_json(features / "report/run.json",
                                   dict(status="completed", index_sha256=task.sha256(features / "index.json")))
                if tokens:
                    task.history_stage(out, "features", "facade_change", [], None)
                else:
                    with self.assertRaisesRegex(ValueError, "save-patch-tokens"):
                        task.history_stage(out, "features", "facade_change", [], None)
            launch.assert_not_called()

    def test_cd_history_full_queue_keeps_independent_jobs_and_excludes_test(self):
        task = importlib.import_module(workflow.COMMANDS["train"]["cd-history"].module)
        with tempfile.TemporaryDirectory() as tmp, patch.object(task.cd.crops_all, "full_selection"), \
                patch.object(task.cd.crops_all, "crop_rows"), patch.object(task.base, "main", return_value=0) as train, \
                patch.object(task, "history_stage") as stage, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp).resolve()
            full = root / "pipeline_full"
            (full / "crops").mkdir(parents=True)
            task.cd.write_json(full / "crops/run.json", {"config": {"manifest_path": "manifest.json"}})
            folder = full / "cd/training/shared"
            folder.mkdir(parents=True)

            def execute(out, name, module, args, explicit):
                self.assertEqual(out, full / "cd")
                self.assertNotIn("test", args)
                if name == "labels":
                    self.assertIn("--coco-background", args)
                    self.assertEqual(args[args.index("--splits") + 1:][:2], ["train", "val"])
                if name == "classifiers":
                    self.assertEqual(len(args[args.index("--models") + 1:]), 6)
                    raise ValueError("missing stable class")
                if name == "spatial":
                    (folder / task.base.INPUTS).touch()

            stage.side_effect = execute
            self.assertEqual(workflow.main(["train", "cd-history", "--with-base", "--root", tmp]), 1)
            self.assertEqual([c.args[1] for c in stage.call_args_list],
                             ["features", "labels", "classifiers", "spatial"])
            train.assert_called_once_with(["--root", str(root), "--device", "cuda:0"])

    def test_cd_base_continues_after_a_single_worker_failure(self):
        pipeline = importlib.import_module("facade_change.2026-12-28_cd_pipeline")
        base = pipeline.base
        with tempfile.TemporaryDirectory() as tmp, patch.object(base.subprocess, "run") as worker:
            root = Path(tmp)
            crops = root / "pipeline_full/crops"
            crops.mkdir(parents=True)
            for name in ("run.json", "dataset.json", "split.json", "manifest.json"):
                (crops / name).write_text("{}")
            options = {name: str(crops / "run.json") for name in (
                "checkpoint_path", "dino_checkpoint", "source_root", "py_utils_root", "dino_root")}
            folder = root / "pipeline_full/cd/training/shared"
            calls = []

            def execute(cmd, **kwargs):
                calls.append(cmd[-1])
                if cmd[-1] == "dino_linear":
                    raise subprocess.CalledProcessError(1, cmd)

            worker.side_effect = execute
            with self.assertRaises(RuntimeError) as failure:
                base.launch(root, folder, options, "python", "cuda:0")
            self.assertEqual(calls, ["prepare", "msdzip", "dino_linear", "dino_cnn", "dino_lora",
                                     "rscd_facade", "rscd_facade_finetuned"])
            self.assertEqual(failure.exception.models, ["dino_linear"])
            failed = {"status": "failed", "failed_models": failure.exception.models}
            self.assertTrue(pipeline.needs_base("semantic_dino", failed))
            for method in ("msdzip_abs", "semantic_dino_cnn", "semantic_dino_lora", "rscd_facade"):
                self.assertFalse(pipeline.needs_base(method, failed))
                self.assertTrue(pipeline.needs_base(method, {"status": "failed"}))
            self.assertEqual(read_json(folder / (base.clock.REPORT + ".json"))["models"]["dino_linear"]["status"],
                             "failed")

    def test_cd_base_plan_is_gpu_only_and_excludes_comparisons(self):
        module = importlib.import_module(workflow.COMMANDS["train"]["cd-base"].module)
        with patch.object(module, "launch") as launch, contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(workflow.main(["train", "cd-base", "--plan-only"]), 0)
            self.assertEqual(tuple(module.JOBS), ("msdzip_abs", "msdzip_mod256", "dino_linear", "dino_cnn",
                                                 "dino_lora", "rscd_facade", "rscd_facade_finetuned"))
            self.assertIn("[6/6]", output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as single:
                self.assertEqual(workflow.main(["train", "cd-base", "--msdzip-only", "--plan-only"]), 0)
            self.assertIn("MSDZip ABS 9×9", single.getvalue())
            self.assertNotIn("dino_linear", single.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                workflow.main(["train", "cd-base", "--device", "cpu"])
            launch.assert_not_called()

    def test_cd_base_replace_only_old_outputs_for_current_crops(self):
        module = importlib.import_module(workflow.COMMANDS["train"]["cd-base"].module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            crops = root / "pipeline_full/crops"
            folder = root / "pipeline_full/cd/training/shared"
            targets = folder.parent / "targets"
            for path in (crops, targets, folder / "pairs"):
                path.mkdir(parents=True)
            module.write_json(crops / "summary.json", dict(index_path="index.json"))
            module.write_json(crops / "index.json", dict(crops=[]))
            module.write_json(crops / "run.json", dict(kind="crop_dataset"))
            sha = module.sha256(crops / "run.json")
            config = dict(jobs=module.JOBS, input_sha256={str(crops / "run.json"): sha})
            module.write_json(folder / module.CONFIG, config)
            module.write_json(targets / "index.json", dict(contract={}, crop_index_sha256=module.sha256(crops / "index.json")))
            module.write_json(targets / "run.json", dict(kind="crop_annotation_targets", status="completed",
                              artifact_sha256={"index.json": module.sha256(targets / "index.json")}))
            (folder / "augmentations").symlink_to(crops, target_is_directory=True)
            with self.assertRaises(ValueError):
                module.replace_old_labels(root, folder)
            self.assertTrue((folder / "pairs").is_dir())
            (folder / "augmentations").unlink()
            module.replace_old_labels(root, folder)
            self.assertFalse(targets.exists())
            self.assertFalse((folder / "pairs").exists())
            self.assertEqual(module.sha256(crops / "run.json"), sha)
            module.write_json(folder / module.CONFIG, dict(config, coco_background=True))
            (folder / "pairs").mkdir()
            module.replace_old_labels(root, folder)
            self.assertTrue((folder / "pairs").exists())

    def test_cd_base_forecast_uses_measured_epochs_and_persists(self):
        module = importlib.import_module(workflow.COMMANDS["train"]["cd-base"].module)
        with tempfile.TemporaryDirectory() as tmp:
            timer = module.clock.Timing(Path(tmp), module.JOBS, "cuda:0")
            for row in timer.rows.values():
                row["probe_epoch_seconds"] = 1.
            timer.rows["msdzip_abs"].update(train_size=20, history=[{"seconds": 8., "train_seconds": 5.,
                                                                      "train_loss": 1.1, "val_score": 1.2}])
            timer.save()
            saved = read_json(timer.path)
            self.assertEqual(saved["models"]["msdzip_abs"]["train_per_second"], 4.)
            self.assertEqual(saved["eta_seconds"], (4 + 5) * 8 + 3 * 20 + 2 * 10)
            self.assertTrue(timer.path.with_suffix(".html").is_file())
            self.assertTrue(timer.path.with_suffix(".csv").is_file())

    def test_msdzip_block_workflow_does_not_relabel_old_results(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        with patch.object(cli, "main", return_value=0) as route:
            workflow.main(["train", "msdzip", "--dataset-run", "input", "--out", "fit"])
        self.assertEqual(route.call_args.args[0][:3], ["msdzip-train", "--layout", "blocks9"])
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            path = data / "runs/old/2026-10-04_msdzip_h0_abs.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")
            options = {}
            cd.msdzip_options("msdzip_abs", options, data, True)
            self.assertEqual(options, dict(layout="blocks9", allow_row_weights=True, checkpoint_path=str(path)))
            with self.assertRaises(FileNotFoundError):
                cd.msdzip_options("msdzip_abs", {"checkpoint_path": str(path)}, data, False)
            fit = data / "pipeline_full/cd/msdzip-9x9"
            fit.mkdir(parents=True)
            (fit / "2026-12-28_msdzip_9x9_h0_abs.pt").write_bytes(b"partial")
            (fit / "run.json").write_text(json.dumps(dict(status="interrupted")))
            with self.assertRaisesRegex(ValueError, "не завершено"):
                cd.msdzip_options("msdzip_abs", {}, data, False)
            cd_dir = data / "cd"
            saved = cd_dir / "configs/2026-12-28-msdzip_abs.local.json"
            saved.parent.mkdir(parents=True)
            saved.write_text(json.dumps(dict(methods=dict(msdzip_abs=dict(checkpoint_path=str(path))))))
            self.assertNotEqual(cd.block_output(cd_dir), cd_dir)
            self.assertFalse(cd.block_output(cd_dir).exists())
            self.assertEqual(read_json(saved)["methods"]["msdzip_abs"]["checkpoint_path"], str(path))

    def test_cd_all_is_separate_and_forwards_valid_history_commands(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        from facade_change.methods.registry import ALL_METHODS

        extra = {"openzl_joint", "openzl_separate", "b11_openzl", "b11_msdzip_openzl"}
        self.assertCountEqual(cd.methods(), (set(ALL_METHODS) - {
            "arib_bps_abs", "arib_bps_mod256", "bcm_net_rgb", "jpegls_abs", "jpegls_mod256",
            "h264_rgb", "geoscd", "msdzip_mod256"}) | extra)
        self.assertEqual(cd.compression.FUSIONS, {
            "dinov2_learned": ("dinov2",),
            "b11_openzl": ("dinov2", "openzl_separate"),
            "b11_msdzip_openzl": ("dinov2", "msdzip_abs", "openzl_separate")})
        for name, parents in cd.compression.FUSIONS.items():
            self.assertTrue(all(cd.methods(full=True).index(parent) < cd.methods(full=True).index(name) for parent in parents))
        self.assertEqual(len(cd.methods()), len(set(cd.methods())))
        parsed = argparse.ArgumentParser.parse_args

        class Parsed(Exception):
            pass

        def verify(parser, argv, *args, **kwargs):
            result = parsed(parser, argv, *args, **kwargs)
            if hasattr(result, "out"):
                raise Parsed
            return result

        with patch.object(cd, "read_json", return_value={"config": {"manifest_path": "manifest.json"}}):
            steps = list(cd.history_steps(Path("subset/cd"), cd.PARTS))
            smoke = list(cd.history_steps(Path("subset/cd/2026-12-28-smoke-2"), ["train"], smoke=True))
        self.assertEqual([s[0] for s in smoke], ["prepared", "history", "features", "history-scores", "labels"])
        self.assertEqual([name for name, _, _, cmd in steps if "--coco-background" in cmd], ["prepared", "labels"])
        self.assertIn("pilot", smoke[1][3])
        for index in (0, 2):
            self.assertIn("--smoke-histories", smoke[index][3])
            self.assertIn(Path("subset/crops"), smoke[index][3])
        for name, _, module, argv in smoke:
            self.assertEqual(module, "facade_change")
            self.assertIn(argv[1], ("prepare", "benchmark"))
            with patch.object(argparse.ArgumentParser, "parse_args", verify), self.assertRaises(Parsed):
                cli.main([*map(str, argv), "--out", str(Path("subset/cd/2026-12-28-smoke-2") / name)])
        done = set()
        for name, deps, module, argv in steps:
            with self.subTest(step=name):
                self.assertTrue(set(deps) <= done)
                self.assertNotIn("crop-histories", argv)
                self.assertNotIn("crops-all", argv)
                self.assertNotIn("align-all", argv)
                if "--device" in argv:
                    self.assertEqual(argv[argv.index("--device") + 1], "cuda:0")
                main = cli.main if module == "facade_change" else importlib.import_module("data_analysis.__main__").main
                with patch.object(argparse.ArgumentParser, "parse_args", verify), self.assertRaises(Parsed):
                    main([*map(str, argv), "--out", str(Path("subset/cd") / name)])
                done.add(name)
        self.assertTrue({"history", "fusion", "classifiers-eval", "spatial-eval", "scenarios"} <= done)

    def test_cd_all_no_training_keeps_full_pairs_and_all_frozen_history_methods(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        root = Path("subset/cd")
        with patch.object(cd, "read_json", return_value={"config": {"manifest_path": "manifest.json"}}):
            steps = list(cd.history_steps(root, cd.PARTS, no_training=True))
            limited = list(cd.history_steps(root, cd.PARTS, smoke=True, no_training=True))
        commands = {name: args for name, _, _, args in steps}
        self.assertEqual(set(commands), {"prepared", "history", "features", "history-scores", "labels", "fusion-fixed"})
        self.assertEqual(commands["history"][:3], ["workflow", "benchmark", "real"])
        self.assertTrue(set(cd.canonical.METHODS).issubset(commands["history"]))
        self.assertTrue(set(cd.PARTS).issubset(commands["history-scores"]))
        self.assertEqual(commands["fusion-fixed"],
                         ["history-fusion", "--run", root / "history", "--all-pairs", "--fixed-only"])
        self.assertFalse(any("--smoke-histories" in args for args in commands.values()))
        self.assertFalse(any(s[0] == "fusion-fixed" for s in limited))
        with patch.object(cd, "run", return_value=0) as run:
            self.assertEqual(cli.main(["workflow", "benchmark", "cd-all", "--no-training"]), 0)
        self.assertTrue(run.call_args.kwargs["no_training"])

    def test_cd_all_filters_methods_dependencies_and_history(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        selected = cd.methods(exclude=["jpegls_*", "h264_rgb", "msdzip_*", "geoscd", "anychange"])
        self.assertEqual(len(selected), 15)
        self.assertNotIn("b11_msdzip_openzl", selected)
        self.assertIn("b11_openzl", selected)
        self.assertEqual(cd.methods(["b11_openzl"]), ["dinov2", "openzl_separate", "b11_openzl"])
        self.assertEqual(cd.methods(["ssim", "rgb_diff", "ssim"]), ["rgb_diff", "ssim"])
        self.assertEqual(cd.methods(["dinov2_block_*", "dinov2_mean"]), ["dinov2"])
        with self.assertRaises(ValueError):
            cd.methods(["does_not_exist"])
        with self.assertRaises(ValueError):
            cd.methods(exclude=["*"])
        with patch.object(cd, "read_json", return_value={"config": {"manifest_path": "manifest.json"}}):
            steps = list(cd.history_steps(Path("subset/cd"), cd.PARTS, selected=selected))
            single = list(cd.history_steps(Path("subset/cd"), cd.PARTS, selected=["ssim"]))
            self.assertEqual(list(cd.history_steps(Path("subset/cd"), cd.PARTS, selected=["h264_rgb"])), [])
        self.assertEqual([s[0] for s in single], ["prepared", "history-parts/ssim"])
        self.assertEqual(single[1][3][single[1][3].index("--methods") + 1], "ssim")
        self.assertEqual({name for name, *_ in steps}, {"prepared", "features", "history-scores", "labels"} |
                         {"history-parts/" + m for m in cd.canonical.METHODS if m in selected})
        with patch.object(cd, "run", return_value=0) as run:
            self.assertEqual(cli.main(["workflow", "benchmark", "cd-all", "--methods", "ssim", "--pairs-only"]), 0)
        self.assertEqual(run.call_args.kwargs["include"], ["ssim"])
        self.assertTrue(run.call_args.kwargs["pairs_only"])

    def test_cd_all_local_rscd_precedes_setup_and_lists_missing_head(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        rs = cd.rscd
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output, \
                patch.object(Path, "home", return_value=Path(tmp)), patch.object(rs, "_checkout") as clone, \
                patch.object(rs, "_download_head") as download, patch.object(cd, "DRIVE", Path(tmp) / "drive"), \
                patch.object(cd, "PRIOR", Path(tmp) / "prior"), patch.object(cd, "choose_python") as choose:
            data = Path(tmp)
            src = data / "sources/Robust-Scene-Change-Detection"
            models = data / "models"
            old = data / "runs/2026-12-28-old/run.json"
            cmu = data / "2026-12-28-cmu.pth"
            diff = models / "dinov2.2CrossAttn.Diff-CMU.pth"
            pscd = models / "dinov2.2CrossAttn.PSCD.pth"
            for path in (src / rs.MODEL, src / "thirdparties/py_utils" / rs.UTILS,
                         data / "sources/dinov2/hubconf.py", models / "dinov2_vits14_pretrain.pth", cmu, diff, old):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            options = {"rscd_cmu": {"checkpoint_path": str(cmu), "trust_checkpoint": True}}
            old.write_text(json.dumps(dict(kind="hypothesis_benchmark", config=dict(method_options=options))))
            self.assertEqual(cd.main(["--root", tmp, "--check-rscd"]), 1)
            self.assertIn("не найден " + pscd.name, output.getvalue())
            download.assert_not_called()
            choose.assert_not_called()
            download.side_effect = lambda path: path.write_bytes(b"fixture")
            sources = cd.config_sources(data, None)
            self.assertEqual(rs.prepare(sources, cd.REPO, cd.PRIOR, cd.DRIVE, cd.checkpoint, setup=True), set())
            download.assert_called_once_with(pscd)
            clone.assert_not_called()
            self.assertEqual(cd.main(["--root", tmp, "--check-rscd"]), 0)
            for method, weight in zip(rs.HEADS, (cmu, diff, pscd)):
                opt = cd.options_for(method, sources, None, "driver")
                self.assertEqual(opt["source_root"], str(src))
                self.assertEqual(opt["py_utils_root"], str(src / "thirdparties/py_utils"))
                self.assertEqual(opt["checkpoint_path"], str(weight))
                self.assertNotIn("trust_checkpoint", opt)

    def test_cd_all_reports_completed_scores_by_split_and_history_mode(self):
        cd = importlib.import_module("facade_change.2026-12-28_cd_all")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            folder = Path(tmp)
            (folder / "history").mkdir()
            (folder / "history/metrics.csv").write_text(
                "method,mode,split,slice_type,buildings,f1,iou,precision,recall,fpr\n"
                "example,history,val,overall,1,0.4,0.3,1,0.25,0\n"
                "example,previous,val,overall,1,0,0,,0,0\n"
                "example,earliest,val,category,1,0.93,0.9,1,1,0\n", encoding="utf-8")
            stages = {name: dict(folder=name, status=status, detail="") for name, status in
                      (("history", "completed"), ("zstd_abs", "failed"))}
            values = [("val", "other", .99), ("train", "none", None), ("train", "zero", 0), ("train", "all", .81)]
            rows = [dict(method=m, split=s, case_count=2, f1=f, fpr=1) for s, m, f in values]
            cd.report(folder, stages, rows, 51, 2, 2, smoke=True)
            cd.print_metrics(folder, stages, rows, smoke=True)
            with (folder / "2026-12-28-metrics.csv").open(encoding="utf-8-sig") as file:
                self.assertEqual([r["method"] for r in csv.DictReader(file)], ["all", "zero", "none", "other"])
            lines = output.getvalue().splitlines()
            self.assertIn("0.8100", next(line for line in lines if line.startswith("all ")))
            self.assertEqual(next(line.split() for line in lines if line.startswith("example ")),
                             ["example", "val", "0.0000", "—", "0.4000"])
            self.assertNotIn("0.9300", (folder / "2026-12-28-report.html").read_text(encoding="utf-8"))
            part = folder / "history-parts/ssim"
            part.mkdir(parents=True)
            (part / "metrics.csv").write_text(
                "method,mode,split,slice_type,buildings,f1,iou,precision,recall,fpr\n"
                "ssim,history,val,overall,1,0.5,0.4,1,0.25,0\n", encoding="utf-8")
            stages["history-parts/ssim"] = dict(folder="history-parts/ssim", status="completed", detail="")
            self.assertCountEqual([row["method"] for row in cd._history_rows(folder, stages)],
                                  ["example", "example", "ssim"])

    def test_agentic_route_keeps_backend_arguments_and_exit_status(self):
        backend = Mock()
        backend.main.return_value = 3
        arguments = ["www", "run", "--questions", "path with spaces", "--out", "new"]
        with patch.object(workflow, "import_module", return_value=backend) as load:
            self.assertEqual(cli.main(["workflow", "agentic", *arguments]), 3)
        load.assert_called_once_with("facade_change.agentic.cli")
        backend.main.assert_called_once_with(arguments)

    def test_dry_run_never_imports_or_executes_backend(self):
        for arguments, expected in (
                (["benchmark", "real", "--prepared", "missing", "--out", "new"],
                 ["run", "--prepared", "missing", "--out", "new"]),
                (["agentic", "inspection", "run", "--out", "new"],
                 ["inspection", "run", "--out", "new"]),
                (["benchmark", "metrics", "--run", "saved", "--out", "new"],
                 ["--run", "saved", "--out", "new"])):
            with self.subTest(arguments=arguments), \
                    patch.object(workflow, "import_module") as load, \
                    patch.object(workflow.subprocess, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(workflow.main(["--dry-run", *arguments]), 0)
            self.assertEqual(json.loads(output.getvalue())["arguments"], expected)
            self.assertEqual(json.loads(output.getvalue())["execution"], "not_started")
            load.assert_not_called()
            run.assert_not_called()

    def test_stage_help_is_lazy_and_invalid_stage_never_loads_models(self):
        for argv, expected in ((["--help"], 0), (["prepare", "--help"], 0),
                               (["train", "--help"], 0), (["unknown", "dataset"], 2)):
            with self.subTest(argv=argv), patch.object(workflow, "import_module") as load, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as caught:
                cli.main(["workflow", *argv])
            self.assertEqual(caught.exception.code, expected)
            load.assert_not_called()

    def test_every_documented_task_has_working_help_without_input_data(self):
        for stage, commands in workflow.COMMANDS.items():
            for task in commands:
                with self.subTest(stage=stage, task=task):
                    result = subprocess.run(
                        [sys.executable, "-B", "-m", "facade_change", "workflow", stage, task, "--help"],
                        cwd=ROOT, text=True, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)

    def test_segmentation_stage_mismatch_is_rejected_before_dispatch(self):
        for argv in (["train", "segmentation", "--evaluate-run=existing"],
                     ["train", "segmentation", "--prepare-only"],
                     ["prepare", "augmentations", "--evaluate-run", "existing"],
                     ["benchmark", "segmentation", "--dataset", "dataset"]):
            with self.subTest(argv=argv), patch.object(workflow, "import_module") as load, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                workflow.main(argv)
            self.assertEqual(caught.exception.code, 2)
            load.assert_not_called()

    def test_training_adapter_preserves_arguments_and_failure(self):
        backend = Mock()
        backend.main.return_value = 2
        arguments = ["--dataset", "data with spaces", "--augmentations", "frozen", "--device", "cpu"]
        with patch.object(workflow, "import_module", return_value=backend) as load:
            self.assertEqual(cli.main(["workflow", "train", "segmentation", *arguments]), 2)
        load.assert_called_once_with("facade_change.segmentation.__main__")
        backend.main.assert_called_once_with(arguments)

    def test_real_modes_are_not_reinterpreted_or_reordered(self):
        backend = Mock()
        backend.main.return_value = None
        with patch.object(workflow, "import_module", return_value=backend):
            self.assertEqual(workflow.main(["benchmark", "real", "--prepared", "saved",
                                            "--modes", "history", "earliest"]), 0)
        backend.main.assert_called_once_with(["run", "--prepared", "saved", "--modes", "history", "earliest"])

    def test_frozen_legacy_evaluator_uses_same_python_and_returns_failure(self):
        with patch.object(workflow.subprocess, "run", return_value=Mock(returncode=7)) as run:
            self.assertEqual(workflow.main(["benchmark", "metrics", "--run", "a run", "--out", "new"]), 7)
        run.assert_called_once_with([sys.executable, "-m", "scripts.real_eval.real_gt_metrics",
                                     "--run", "a run", "--out", "new"], check=False)


class CrossCheckoutParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "scripts/2026-11-17-compare-parity.py"
        spec = importlib.util.spec_from_file_location("cross_checkout_parity", path)
        cls.parity = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.parity)

    def test_only_declared_timing_is_excluded_from_metrics(self):
        artifact = "rgb/metrics.json"
        left = {"cases": [{"scoring_seconds": 1.0, "f1": 0.5,
                           "source_year": 2010, "score_sha256": "original"}]}
        right = json.loads(json.dumps(left))
        right["cases"][0]["scoring_seconds"] = 2.0
        expected = self.parity.normalize(left, artifact, ())
        self.assertEqual(expected, self.parity.normalize(right, artifact, ()))
        for key, changed in (("f1", 0.6), ("source_year", 2020),
                             ("score_sha256", "different")):
            altered = json.loads(json.dumps(right))
            altered["cases"][0][key] = changed
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.parity.require_equal(
                    expected, self.parity.normalize(altered, artifact, ()), "metrics")

    def test_full_exposure_preserves_order_geometry_and_pixel_identity(self):
        artifact = "agent/questions/q/policy/exposure.json"
        value = {"evidence": {"photo": {
            "image_sha256": "pixels", "observation_ids": ["2009", "2015"],
            "geometry": {"crop_shape": [10, 20]}}}, "tools": []}
        expected = self.parity.normalize(value, artifact, ())
        for key, replacement in (("image_sha256", "other pixels"),
                                 ("observation_ids", ["2015", "2009"]),
                                 ("geometry", {"crop_shape": [20, 10]})):
            altered = json.loads(json.dumps(value))
            altered["evidence"]["photo"][key] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.parity.require_equal(
                    expected, self.parity.normalize(altered, artifact, ()), "exposure")

    def test_saved_verification_fails_for_modified_added_or_deleted_fixture(self):
        for mutation in ("modify", "add", "delete"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                fixtures = out / "fixtures"
                fixtures.mkdir()
                source = fixtures / "rgb.png"
                source.write_bytes(b"immutable fixture")
                self.parity.write(out / "fixture-sha256.json",
                                  self.parity.file_snapshot(fixtures))
                self.parity.write(out / self.parity.REPORT, {"commits": {}})
                if mutation == "modify":
                    source.write_bytes(b"changed pixels")
                elif mutation == "add":
                    (fixtures / "unexpected.png").write_bytes(b"extra")
                else:
                    source.unlink()
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    status = self.parity.main(["--out", str(out), "--verify-only"])
                self.assertEqual(status, 1)
                self.assertIn("fixture mutation", error.getvalue())


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required for the established RGB fixture")
class WorkflowSyntheticTests(unittest.TestCase):
    def test_preparation_benchmark_gallery_preserve_legacy_numbers_and_inputs(self):
        from test_hypothesis_dataset import HypothesisDatasetTests
        from facade_change.hypothesis_benchmark import run_hypothesis_benchmark
        fixture = HypothesisDatasetTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        before = {p: p.read_bytes() for p in fixture.parent.rglob("*") if p.is_file()}
        data, result, legacy = (fixture.root / name for name in ("prepared", "benchmark", "legacy"))
        with contextlib.redirect_stdout(io.StringIO()), \
                patch("facade_change.benchmark_progress._load_tqdm", return_value=None):
            self.assertEqual(cli.main(["workflow", "prepare", "synthetic", "--crop-run", str(fixture.parent),
                                       "--config", str(fixture.config), "--out", str(data)]), 0)
            self.assertEqual(cli.main(["workflow", "benchmark", "synthetic", "--dataset-run", str(data),
                                       "--methods", "rgb_diff", "ssim", "--out", str(result)]), 0)
            run_hypothesis_benchmark(data, legacy, methods=["rgb_diff", "ssim"])
        self.assertEqual(read_json(result / "threshold_selection.json"), read_json(legacy / "threshold_selection.json"))
        new_rows, old_rows = (read_json(p / "metrics.json")["cases"] for p in (result, legacy))
        keys = ("method", "case_id", "building_id", "split", "threshold", "tp", "fp", "fn", "tn",
                "score_sha256", "prediction_sha256")
        self.assertEqual([{k: r[k] for k in keys} for r in new_rows],
                         [{k: r[k] for k in keys} for r in old_rows])
        self.assertTrue((result / "gallery.html").is_file())
        self.assertTrue(list((result / "heatmaps").rglob("*.png")))
        self.assertEqual({p: p.read_bytes() for p in before}, before)


def load_tests(loader, tests, pattern):
    # unittest discovery skips ISO-dated filenames because '-' is not an identifier.
    filenames = (
        "test_2026-11-04_history_benchmark.py",
        "test_2026-11-10_inspection.py",
        "test_2026-11-16_inspection.py",
        "test_2026-11-16_resource_verification.py",
    )
    for filename in filenames:
        path = Path(__file__).with_name(filename)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tests.addTests(loader.loadTestsFromModule(module))
    return tests


if __name__ == "__main__":
    unittest.main()
