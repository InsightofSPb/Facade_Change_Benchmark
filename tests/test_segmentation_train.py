"""CPU training integration and native-pixel validation ownership contracts."""
import importlib.util
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from facade_change.io import read_json, run_record, sha256, write_json


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_COCO = importlib.util.find_spec("pycocotools") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    from facade_change.segmentation import data as segmentation_data
    from facade_change.segmentation.model import FrozenDinoSegmenter
    from facade_change.segmentation.prepared import PreparedAugmentations, prepare_augmentations
    from facade_change.segmentation.train import (OnlineTrainingMetrics, dino_paths, ownership_masks,
                                                   train, train_evaluation_epochs)

    class TinyBackbone(nn.Module):
        patch_size = 14
        embed_dim = 6

        def __init__(self):
            super().__init__()
            self.project = nn.Conv2d(3, self.embed_dim, kernel_size=14, stride=14)

        def get_intermediate_layers(self, value, n, reshape):
            if not reshape:
                raise AssertionError("segmentation requires feature maps")
            feature = self.project(value)
            return tuple(feature * (index + 1) for index in range(n))


def make_grid(width, height, size, xs, ys):
    return [
        {"crop_id": f"{x}:{y}", "x": x, "y": y,
         "width": min(size, width - x), "height": min(size, height - y)}
        for y in ys for x in xs
    ]


@unittest.skipUnless(HAS_TORCH, "optional torch dependency is unavailable")
class OwnershipTests(unittest.TestCase):
    def test_amp_overflow_retries_same_batch_once_before_optimizer_step(self):
        module = importlib.import_module("facade_change.segmentation.train")
        model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=128.)
        rgb = torch.tensor([[.1, .2], [.4, .5]])
        before = model[1].bias.detach().clone()
        calls = []

        def loss(logits, *unused):
            calls.append(logits.detach().clone())
            if len(calls) == 1:
                logits.register_hook(lambda grad: torch.full_like(grad, float("inf")))
            return logits.mean()

        with patch.object(module, "_autocast", side_effect=lambda device, on: torch.autocast("cpu", enabled=False)), \
                patch.object(module, "masked_multilabel_loss", side_effect=loss):
            _, _, retried = module._backward_batch(model, list(model.parameters()), optimizer, scaler,
                                                   rgb, None, None, True, list(model[0].buffers()))
        self.assertTrue(retried)
        self.assertEqual(len(calls), 2)
        torch.testing.assert_close(calls[0], calls[1])
        self.assertEqual(model[0].num_batches_tracked.item(), 1)
        self.assertEqual(scaler.get_scale(), 64.)
        torch.testing.assert_close(before, model[1].bias)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model[1].bias))
        with patch.object(module, "masked_multilabel_loss", side_effect=lambda x, *_: x.sum() * float("nan")):
            with self.assertRaisesRegex(RuntimeError, "Non-finite training loss"):
                module._backward_batch(model, list(model.parameters()), optimizer, scaler, rgb, None, None, True)

    def test_maskclip_depth_paths_and_checkpoint(self):
        from copy import deepcopy
        from types import SimpleNamespace

        from facade_change.segmentation import checkpoint_snapshot
        from facade_change.segmentation.train import _save_checkpoint

        mc = importlib.import_module("facade_change.segmentation.2026-12-29_maskclip")
        loader = importlib.import_module("facade_change.segmentation.2026-12-29_clip_weights")

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.clip = nn.Module()
                v = self.clip.visual = nn.Module()
                v.proj = nn.Parameter(torch.randn(8, 4))
                v.ln_post = nn.LayerNorm(8)
                v.transformer = nn.Module()
                b = nn.Module()
                b.attn = nn.MultiheadAttention(8, 2)
                b.ln_1, b.ln_2 = nn.LayerNorm(8), nn.LayerNorm(8)
                b.mlp = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
                v.transformer.resblocks = nn.ModuleList([b])
                self.prefix = nn.Linear(3, 8)

            @torch.no_grad()
            def clip_dense(self, rgb):
                v = self.clip.visual
                b = v.transformer.resblocks[-1]
                tokens = self.prefix(rgb.flatten(2).transpose(1, 2))
                x = torch.cat([tokens[:, :1], tokens], dim=1)
                self._hook = {"v": x}
                qkv = nn.functional.linear(b.ln_1(x), b.attn.in_proj_weight, b.attn.in_proj_bias)
                y = x + b.attn.out_proj(qkv.chunk(3, dim=-1)[2])
                raw = v.ln_post(y + b.mlp(b.ln_2(y)))[:, 1:] @ v.proj
                return raw.transpose(1, 2).reshape(len(x), -1, *rgb.shape[-2:])

        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(4)
            source, inputs = Encoder(), torch.rand(2, 3, 3, 4)
            text = nn.functional.normalize(torch.randn(3, 4))
            for name in ("maskclip_ft", "maskclip_ft_depth1"):
                stock = SimpleNamespace(model=deepcopy(source), prototypes=SimpleNamespace(prototypes=text))
                model = mc.MaskClipProjection(stock, name)
                audit = mc.SmokeAudit(model)
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
                model(inputs).square().mean().backward()
                audit.before_step(inputs)
                optimizer.step()
                audit.after_step()
                config = dict(maskclip={}, architecture=model.architecture)
                picked = {}
                path = Path(folder) / "best.pth"
                _save_checkpoint(path, model, optimizer, 1, config, {}, .25, selection=picked)
                snapshot, _ = checkpoint_snapshot(path, picked["sha256"])
                if "weights_only" in inspect.signature(torch.load).parameters:
                    saved = loader._read_via_worker(torch, snapshot, sys.executable)
                else:
                    saved = loader.load(torch, snapshot)
                self.assertTrue(audit.verify_reload(saved)["frozen_unchanged"])
                restored = deepcopy(source)
                mc.restore_visual(saved, restored.clip.visual, name)
                actual = restored.clip_dense(inputs).movedim(1, -1)
                expected = (nn.functional.normalize(actual, dim=-1) @ text.T).movedim(-1, 1) * 100
                torch.testing.assert_close(model(inputs), expected, atol=1e-4, rtol=1e-5)
                old = source.clip.visual.transformer.resblocks[-1].attn
                new = restored.clip.visual.transformer.resblocks[-1].attn
                self.assertTrue(torch.equal(old.in_proj_weight[:16], new.in_proj_weight[:16]))
                self.assertEqual(torch.equal(old.in_proj_weight[16:], new.in_proj_weight[16:]),
                                 name == "maskclip_ft")

    def test_layer_probes_and_set_attention_share_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            self.check_layer_probes()

    def check_layer_probes(self):
        class Blocks(TinyBackbone):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList(nn.Identity() for _ in range(12))
                self.norm = nn.LayerNorm(self.embed_dim)

            def prepare_tokens_with_masks(self, x):
                return self.project(x).flatten(2).transpose(1, 2)

            def get_intermediate_layers(self, x, n, reshape):
                self.selected = n
                return tuple(self.project(x) * (i + 1) for i in n)

        x = torch.linspace(0, 1, 3 * 56 * 56).reshape(1, 3, 56, 56)
        for head, blocks in (("linear_last", [11]), ("linear_spaced", [2, 5, 8, 11])):
            model = FrozenDinoSegmenter(Blocks(), 2, head=head)
            self.assertEqual(model(x).shape, (1, 2, 56, 56))
            self.assertEqual(model.backbone.selected, blocks)
        model = FrozenDinoSegmenter(Blocks(), 2, head="set")
        with self.assertRaises(ValueError):
            model.disable_set_ao()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        model(x).square().mean().backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            before = model(x)
            model.disable_set_ao()
            after = model(x)
        self.assertTrue(torch.isfinite(after).all())
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))

    def test_full_image_callback_predicts_unannotated_crops_once_without_scoring_them(self):
        from types import SimpleNamespace
        from facade_change.segmentation.train import evaluate
        rows = make_grid(64, 32, 32, [0, 32], [0])
        categories = [{"id": 3, "name": "CRACK"}]
        calls, images = [], []
        class PositiveModel(nn.Module):
            def forward(self, values):
                calls.append(len(values))
                return torch.ones((len(values), 1, *values.shape[-2:]), device=values.device)
        def crop(image_id, row):
            rgb = np.full((32, 32, 3), row["x"], np.uint8)
            target = np.zeros((1, 32, 32), bool)
            if row["x"] == 0:
                target[:, 1:3, 2:4] = True
            return rgb, target, target.any(0)
        data = SimpleNamespace(categories=categories, crop_size=32, coco_background=False,
                               metadata={"supervision": "only annotated pixels"},
                               images={1: {"split": "test", "building_id": "test-facade", "width": 64, "height": 32}},
                               crops_by_image={1: rows}, crop=crop)
        report = evaluate(PositiveModel(), data, [1], "cpu", 1, split="test",
                          image_prediction_callback=lambda **row: images.append(row))
        self.assertEqual(calls, [1, 1])
        self.assertTrue(images[0]["prediction"].all())
        self.assertEqual(images[0]["target"].sum(), 4)
        self.assertEqual(images[0]["valid"].sum(), 4)
        self.assertTrue((images[0]["rgb"][:, 32:] == 32).all())
        self.assertEqual(report["image_records"][0]["counts"], [[4, 0, 0]])
        self.assertEqual(report["image_records"][0]["loss_stats"]["valid_pixels"], 4)

    def test_full_train_schedule_always_includes_final_without_changing_val(self):
        self.assertEqual(train_evaluation_epochs(20, .2), [4, 8, 12, 16, 20])
        self.assertEqual(train_evaluation_epochs(7, .4), [3, 6, 7])
        self.assertEqual(train_evaluation_epochs(1, .2), [1])
        for fraction in (0, -1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                train_evaluation_epochs(20, fraction)

    def test_online_counts_match_pooled_batch_labels_and_preserve_group_overlaps(self):
        from facade_change.segmentation.metrics import (confusion_counts, group_confusion_counts,
                                                       loss_statistics)
        categories = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]
        groups = [{"name": "both", "channels": [0, 1], "category_ids": [1, 2],
                   "category_names": ["a", "b"]}]
        values = torch.tensor([[[[1., -2.], [.1, 3.]], [[2., .5], [-1., -3.]]]])
        target = torch.tensor([[[[1., 1.], [0., 0.]], [[1., 0.], [1., 0.]]]])
        valid = torch.tensor([[[True, True], [True, False]]])
        metric = OnlineTrainingMetrics(categories, groups, "cpu")
        metric.update(values, target, valid)
        metric.update(-values, target, valid)
        report = metric.report(.3)
        expected = sum(confusion_counts(v[0].numpy() >= 0, target[0].bool().numpy(), valid[0].numpy())
                       for v in (values, -values))
        np.testing.assert_array_equal([[r[k] for k in ("tp", "fp", "fn")]
                                       for r in report["per_class"]], expected)
        group_expected = sum(group_confusion_counts(v[0].numpy() >= 0, target[0].bool().numpy(),
                                                     valid[0].numpy(), groups) for v in (values, -values))
        np.testing.assert_array_equal([[r[k] for k in ("tp", "fp", "fn")]
                                       for r in report["per_group"]], group_expected)
        self.assertEqual(report["samples"], 2)
        self.assertEqual(report["valid_pixel_observations"], 6)
        self.assertFalse(report["checkpoint_selection"])
        expected_bce = np.mean([loss_statistics(v.sigmoid()[0].numpy(), target[0].bool().numpy(),
                                               valid[0].numpy(), logits=v[0].numpy())["bce_sum"]
                               for v in (values, -values)]) / 3
        self.assertAlmostEqual(report["primary"]["bce"], expected_bce, places=6)

    def test_edge_anchored_overlapping_grid_counts_each_native_pixel_once(self):
        width, height, size = 16, 17, 8
        # Last crops are edge-anchored and therefore overlap more than the stride.
        rows = make_grid(width, height, size, [0, 6, 8], [0, 6, 9])
        masks = ownership_masks(rows, width, height, size)
        coverage = np.zeros((height, width), dtype=np.uint8)
        for row in rows:
            x, y, w, h = (row[key] for key in ("x", "y", "width", "height"))
            coverage[y:y+h, x:x+w] += masks[row["crop_id"]][:h, :w]
        np.testing.assert_array_equal(coverage, np.ones_like(coverage))

    def test_padding_is_not_owned(self):
        rows = make_grid(5, 3, 8, [0], [0])
        mask = ownership_masks(rows, 5, 3, 8)["0:0"]
        self.assertEqual(mask.sum(), 15)
        self.assertTrue(mask[:3, :5].all())
        self.assertFalse(mask[3:].any())
        self.assertFalse(mask[:, 5:].any())

    def test_holes_missing_tiles_and_boundaries_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "uncovered gaps"):
            ownership_masks(make_grid(18, 8, 8, [0, 10], [0]), 18, 8, 8)
        rows = make_grid(14, 14, 8, [0, 6], [0, 6])
        with self.assertRaisesRegex(ValueError, "complete rectangular grid"):
            ownership_masks(rows[:-1], 14, 14, 8)
        with self.assertRaisesRegex(ValueError, "image boundaries"):
            ownership_masks(make_grid(14, 8, 8, [6], [0]), 14, 8, 8)

    def test_methods_config_paths_are_resolved_at_each_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_folder = root / "configs"
            config_folder.mkdir()
            source = root / "source"
            source.mkdir()
            (source / "hubconf.py").write_text("# local fixture")
            weights = root / "weights.pth"
            weights.write_bytes(b"fixture")
            write_json(root / "methods.json", {"methods": {"dinov2": {
                "source_root": "source", "checkpoint_path": "weights.pth"}}})
            write_json(config_folder / "benchmark.json", {"methods_config": "../methods.json"})
            actual_root, actual_weights, hashes = dino_paths(config_folder / "benchmark.json")
            self.assertEqual(actual_root, str(source))
            self.assertEqual(actual_weights, str(weights))
            self.assertEqual(len(hashes), 2)
            write_json(root / "recursive.json", {"methods_config": "recursive.json"})
            with self.assertRaisesRegex(ValueError, "Recursive"):
                dino_paths(root / "recursive.json")


@unittest.skipUnless(HAS_TORCH and HAS_COCO, "optional torch/pycocotools dependencies unavailable")
class TrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "prepared"
        self.dataset.mkdir()
        categories = [
            {"id": 11, "name": "DELAMINATION"},
            {"id": 3, "name": "CRACK"},
            {"id": 9, "name": "REPAIRS"},
        ]
        manifest_images, coco_images, annotations, crops = [], [], [], []
        for image_id, split in enumerate(("train", "train", "val", "test"), 1):
            path = self.dataset / f"image-{image_id}.png"
            rgb = np.zeros((32, 35, 3), dtype=np.uint8)
            rgb[..., 0] = np.arange(35, dtype=np.uint8)[None] * 5
            rgb[..., 1] = np.arange(32, dtype=np.uint8)[:, None] * 5
            rgb[..., 2] = 50 + image_id * 20  # Distinct image bytes across splits.
            Image.fromarray(rgb).save(path)
            image_hash = sha256(path)
            manifest_images.append({
                "image_id": image_id, "file_name": path.name, "image_path": str(path),
                "sha256": image_hash, "width": 35, "height": 32,
                "building_id": f"facade-{image_id}", "view_id": f"view-{image_id}",
                "metadata_status": "reviewed", "split": split,
            })
            coco_images.append({"id": image_id, "file_name": path.name, "width": 35, "height": 32})
            for row in make_grid(35, 32, 32, [0, 3], [0]):
                crops.append({**row, "crop_id": f"{image_id}:{row['crop_id']}",
                              "image_id": image_id, "image_path": str(path),
                              "image_sha256": image_hash, "building_id": f"facade-{image_id}",
                              "view_id": f"view-{image_id}", "split": split,
                              "pad_right": 0, "pad_bottom": 0})
            if split != "test":
                # The labels intentionally overlap: CRACK and REPAIRS must coexist.
                for category_id, polygon in (
                    (3, [2, 2, 20, 2, 20, 26, 2, 26]),
                    (9, [10, 5, 30, 5, 30, 30, 10, 30]),
                    (11, [0, 20, 8, 20, 8, 32, 0, 32]),
                ):
                    annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                        "category_id": category_id, "segmentation": [polygon]})
            else:
                annotations.append({"id": 999, "image_id": image_id,
                                    "category_id": 999, "segmentation": None})
        write_json(self.dataset / "coco.json", {
            "images": coco_images, "categories": categories, "annotations": annotations,
        })
        write_json(self.dataset / "manifest.json", {"images": manifest_images, "categories": categories})
        write_json(self.dataset / "split.json", {})
        (self.dataset / "crops.jsonl").write_text("".join(json.dumps(row) + "\n" for row in crops))
        write_json(self.dataset / "dataset.json", {
            "kind": "semantic_crop_index", "crop_size": 32, "source_coco": "coco.json",
            "source_coco_sha256": sha256(self.dataset / "coco.json"), "manifest": "manifest.json",
            "crops": "crops.jsonl", "split": "split.json", "categories": categories,
        })
        # The TEST image is genuinely unavailable: successful TRAIN/VAL cannot have read it.
        (self.dataset / "image-4.png").unlink()
        self.source = self.root / "dino_source"
        self.source.mkdir()
        (self.source / "hubconf.py").write_text("# The model loader is mocked in this CPU test.")
        self.weights = self.root / "weights.pth"
        torch.save({}, self.weights)

    def _tiny_run_inputs(self):
        from tests.test_segmentation_model import TinyDino

        torch.manual_seed(42)
        torch.save(TinyDino().state_dict(), self.weights)
        (self.source / "hubconf.py").write_text(
            "from tests.test_segmentation_model import TinyDino\n"
            "def dinov2_vits14(pretrained):\n"
            "    assert not pretrained\n"
            "    return TinyDino()\n")
        augmentations = self.root / "augmentations"
        prepare_augmentations(self.dataset, augmentations)
        return dict(dataset=self.dataset, augmentations=augmentations, device="cpu",
                    source_root=self.source, checkpoint=self.weights, smoke=True, batch_size=2)

    def test_cd_shared_geometry_matches_multilabel_and_pair_masks(self):
        from facade_change.augmentations import training_policy, training_variants, transform_training_crop

        policy = training_policy([dict(id="light", kind="exposure"), dict(id="hide", kind="occlusion")])
        out = self.root / "shared"
        data = segmentation_data.PreparedData(self.dataset)
        summary = prepare_augmentations(data, out, shared=policy)
        self.assertEqual(summary["train_augmented"], 2 * summary["train_originals"])
        self.assertEqual(summary["cutmix_samples"] + summary["cutout_samples"], 0)
        prepared = PreparedAugmentations(out, data)
        for row in prepared.records:
            if not row["variant"]:
                continue
            self.assertEqual(row["split"], "train")
            crop = row["crop"]
            recipes = training_variants(policy, row["source"]["image_sha256"], crop["x"], crop["y"])
            self.assertEqual(row["recipe"], recipes[row["variant"] - 1])
            rgb, targets, valid = prepared.load(row)
            self.assertTrue(np.array_equal(valid, targets.any(axis=0)))
        # A flip must move the same marker in both RGB images and both label formats.
        recipe = dict(flip=True, degrees=0., scale=1., shift=[0., 0.], scenario=policy["scenarios"][0])
        mask = np.zeros((16, 16), bool)
        mask[6, 2] = True
        image = np.repeat(mask[..., None], 3, axis=2).astype(np.uint8) * 100
        support = np.ones_like(mask)
        _, rgb, _, _, labels = transform_training_crop(image, support, np.stack([mask, mask]), recipe)
        a, h0, b, _, y = transform_training_crop(image, support, mask.astype(np.uint8), recipe, later=image)
        np.testing.assert_array_equal(rgb, h0)
        np.testing.assert_array_equal(b, h0)
        for grid in (a[..., 0] > 0, b[..., 0] > 0, *labels, y):
            np.testing.assert_array_equal(grid, mask[:, ::-1])
        valid = support.copy()
        valid[2, 1] = False
        _, _, _, moved, labels = transform_training_crop(image, support, mask[None], recipe, valid=valid)
        np.testing.assert_array_equal(moved, valid[:, ::-1])
        self.assertTrue((moved & ~labels[0]).any())

    def test_cd_queue_resumes_dino_after_an_epoch_without_changing_weights(self):
        options = dict(self._tiny_run_inputs(), smoke=False, resume=True, epochs=2, lora_rank=2)
        out = self.root / "resumed"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                train(out=out, on_epoch=unittest.mock.Mock(side_effect=KeyboardInterrupt), **options)
            events = []
            train(out=out, on_epoch=lambda h, n: events.append(len(h)), **options)
            train(out=self.root / "continuous", **options)
        self.assertEqual(events, [2])
        a = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
        b = torch.load(self.root / "continuous/last.pth", map_location="cpu", weights_only=True)
        for key in ("head_state_dict", "lora_state_dict", "val_miou"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)

    @staticmethod
    def _legacy_linear(folder):
        """Write the same linear tensors in the parent revision's v1 format."""
        path = folder / "best.pth"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved.update(schema_version=1, kind="frozen_dinov2_semantic_head")
        del saved["lora_state_dict"]
        del saved["config"]["architecture"]
        del saved["backbone_provenance"]["architecture"]
        del saved["backbone_provenance"]["lora_block_indices"]
        torch.save(saved, path)
        write_json(folder / "config.json", saved["config"])
        record = read_json(folder / "run.json")
        record.update(config=saved["config"], model=saved["backbone_provenance"])
        record["config_sha256"] = run_record(record["kind"], saved["config"])["config_sha256"]
        for name in ("config.json", "best.pth"):
            record["artifact_sha256"][name] = sha256(folder / name)
        write_json(folder / "run.json", record)

    def _check_worker_substitution(self, legacy):
        from scripts.real_eval import semantic_remote, semantic_routes

        index = self.dataset / "dataset.json"
        write_json(index, dict(read_json(index), crop_stride=32))
        inputs = self._tiny_run_inputs()
        active, other = self.root / "active", self.root / "other"
        train(**inputs, out=active, seed=42, lora_rank=0 if legacy else 8)
        if legacy:
            self._legacy_linear(active)
        train(**inputs, out=other, seed=24, lora_rank=8)
        expected = sha256(active / "best.pth")
        self.assertNotEqual(expected, sha256(other / "best.pth"))
        config = self.root / "2026-12-22-method.json"
        grid = self.root / "2026-12-22-grid.json"
        spec = dict(kind="dino_semantic", training_run=str(active), device="cpu",
                    confidence=.5, crop_size=32, crop_stride=32)
        write_json(config, dict(segmenters=dict(dino_semantic=spec)))
        write_json(grid, dict(schema="s2-grid-v1", class_ids=[3, 9, 11], linear_class_ids=[],
                              connectivity=8, area_edges_px2=[8, 32], seam_width_px=1,
                              boundary_tolerance_px=1, path_tolerance_px=1))
        # Intervene only between worker preflight and scorer construction. The
        # real worker then returns its own metadata, grids and predictions.
        script = """
from pathlib import Path
from scripts.real_eval import semantic_adapters as adapters, semantic_worker

init = adapters._DinoSegmenter.__init__


def substitute(self, config, vocabulary):
    path = Path(config["training_run"])
    backup, other = path.with_name("backup"), path.with_name("other")
    path.rename(backup)
    other.rename(path)
    try:
        init(self, config, vocabulary)
    finally:
        path.rename(other)
        backup.rename(path)


adapters._DinoSegmenter.__init__ = substitute
semantic_worker.main()
"""
        launch = semantic_remote._worker_launch

        def invoke(phase):
            def worker(options):
                exe, root, env, cmd = launch(options)
                grid_name = "shift" if options.get("s2_offset") else "native"
                if "s1_assets_sha256" in options and phase == grid_name:
                    cmd = [str(exe), "-s", "-B", "-u", "-c", script]
                return exe, root, env, cmd

            out = self.root / phase
            args = ["s1-compare-batch", "--config", str(config), "--dataset", str(index),
                    "--split", "val", "--image-ids", "3", "--include-gla-clip",
                    "--refine-lposs", "2", "--refine-yoloe", "2", "--s2-grid", str(grid),
                    "--out", str(out)]
            with patch.object(semantic_remote, "_worker_launch", worker):
                code = semantic_routes.main(args)
            batch = read_json(out / "batch.json")
            self.assertEqual(sha256(active / "best.pth"), expected)
            self.assertEqual((batch["status"], batch["comparison_complete"]),
                             ("incomplete", False))
            if phase in ("native", "shift"):
                self.assertEqual(code, 1)
                self.assertFalse(list((out / "cache/objects").glob("*.npz")))
                self.assertFalse(list((out / "cache/records").glob("*.json")))
            else:
                self.assertEqual(code, 2)  # Five methods deliberately unavailable.
                self.assertEqual(batch["s2"]["errors"], [])
            frame, = batch["frames"]
            return frame["methods"]["dino_semantic"], frame["s2"], batch["s2"]["errors"]

        control, clean, _ = invoke("clean")
        self.assertEqual(control["status"], "completed")
        self.assertEqual(control["plan"], "S1.0" if legacy else "S1.3")
        self.assertEqual(clean["shift"]["status"], "completed")
        controls = [row for row in clean["classes"] if row["grid"] == "control"]
        self.assertEqual(len(controls), 3)
        with self.subTest(phase="native"):
            native, s2, _ = invoke("native")
            self.assertEqual(native["status"], "failed")
            self.assertIn("best.pth", native["reason"])
            self.assertNotIn("cache_key", native)
            self.assertEqual(s2["classes"], [])
        with self.subTest(phase="shift"):
            native, s2, errors = invoke("shift")
            self.assertEqual(native["status"], "completed")
            self.assertEqual(native["artifact_sha256"], control["artifact_sha256"])
            self.assertEqual(s2["shift"]["status"], "failed")
            self.assertNotIn("cache_key", s2["shift"])
            error, = errors
            self.assertIn("best.pth", error["reason"])
            self.assertEqual(s2["classes"], controls)
        native, retry, _ = invoke("retry")
        self.assertEqual(native["artifact_sha256"], control["artifact_sha256"])
        self.assertEqual(retry["shift"]["artifact_sha256"], clean["shift"]["artifact_sha256"])
        self.assertEqual(retry["classes"], clean["classes"])

    def test_worker_rejects_same_rank_checkpoint_substitution(self):
        self._check_worker_substitution(legacy=False)

    def test_worker_rejects_legacy_to_lora_substitution(self):
        self._check_worker_substitution(legacy=True)

    def test_training_modes_optimizer_exports_and_semantic_adapter(self):
        from facade_change.segmentation.evaluate import _load_trained_model, evaluate_checkpoint
        from scripts.real_eval import semantic_adapters as adapters
        from scripts.real_eval import semantic_routes as routes

        s1 = importlib.import_module("scripts.real_eval.2026-12-16_s1_check")
        inputs = self._tiny_run_inputs()
        expected_orders, fingerprints = [], set()
        adamw, clip = torch.optim.AdamW, torch.nn.utils.clip_grad_norm_
        original_load = PreparedAugmentations.load
        with Image.open(self.dataset / "image-3.png") as image:
            rgb = np.array(image)

        def track_sample(instance, row):
            if row["split"] == "train":
                order.append((row["image_id"], row["crop_id"], row["variant"]))
            return original_load(instance, row)

        for plan, head, rank in (("S1.0", "linear", 0), ("S1.2", "cnn", 0), ("S1.3", "linear", 8)):
            folder, order = self.root / plan, []
            with self.subTest(plan=plan), patch.object(PreparedAugmentations, "load", track_sample), \
                    patch.object(torch.optim, "AdamW", wraps=adamw) as build, \
                    patch.object(torch.nn.utils, "clip_grad_norm_", wraps=clip) as clipped:
                summary = train(**inputs, out=folder, head=head, lora_rank=rank)
                expected_orders.append(order)
                params = build.call_args.args[0]
                self.assertEqual(len(params), len(set(map(id, params))))
                self.assertEqual(len(params), 20 if rank else 6 if head == "cnn" else 4)
                self.assertTrue(all(p.requires_grad for p in params))
                self.assertEqual(sum(p.numel() for p in params), summary["trainable_parameters"])
                self.assertEqual(summary["optimizer_updates"], 6)
                self.assertEqual(clipped.call_count, 6)
                for call in clipped.call_args_list:
                    self.assertEqual(list(map(id, params)), list(map(id, call.args[0])))
                    self.assertEqual(call.args[1], 1.)
                self.assertGreater(summary["elapsed_seconds"], 0)
                self.assertIsNone(summary["peak_cuda_allocated_bytes"])
                self.assertFalse(summary["test_evaluated"])

                for name in ("best.pth", "last.pth", "best-train.pth"):
                    saved = torch.load(folder / name, map_location="cpu", weights_only=True)
                    loaded, _ = _load_trained_model(saved, "cpu")
                    self.assertEqual(loaded.architecture["lora_rank"], rank)
                    self.assertEqual(loaded.architecture["head"], head)
                    self.assertEqual(len(saved["lora_state_dict"]), 4 if rank else 0)
                    with torch.no_grad():
                        output = loaded(torch.from_numpy(rgb[:32, :32]).permute(2, 0, 1)[None] / 255.)
                    if name == "best.pth":
                        reference = output
                    else:  # All three checkpoints are from the sole smoke epoch.
                        torch.testing.assert_close(output, reference, rtol=0, atol=1e-6)

                out = self.root / (plan + "-eval")
                result = evaluate_checkpoint(folder, out, device="cpu", evaluation_mode="originals",
                                             export_probabilities=True)
                self.assertFalse(result["test_evaluated"])
                self.assertEqual(result["exported_crops"], 2)
                self.assertEqual(result["splits"]["val"], summary["metrics"])
                spec = dict(kind=s1.DINO, training_run=str(folder), device="cpu", confidence=.5,
                            crop_size=32, crop_stride=32)
                report = s1.inventory({"segmenters": {"probe": spec}}, routes.variants,
                                      routes.vocabulary_key)
                origin = report["segmenters"]["probe"]["origin"]
                self.assertEqual(origin["plan"], plan)
                self.assertEqual(origin["same_as_s1_1"], plan == "S1.0")
                adapter = adapters.make_segmenter(spec, [])
                fingerprints.add(adapters.asset_fingerprint(adapter.metadata["provenance"]))
                try:
                    scores = adapter.predict(rgb)["scores"]
                finally:
                    adapter.close()
                for line in (out / "probabilities.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    x = row["crop"]["x"]
                    with np.load(out / row["path"]) as archive:
                        mask = archive["valid"]
                        np.testing.assert_allclose(
                            scores[:, :, x:x+32][:, mask], archive["probabilities"][:, mask],
                            atol=1e-6, rtol=0)
        self.assertEqual(len(fingerprints), 3)
        self.assertGreaterEqual(len(expected_orders[0]), 12)
        self.assertEqual(expected_orders, [expected_orders[0]] * 3)

    def test_reject_incomplete_or_misdeclared_checkpoint_before_metrics(self):
        from facade_change.segmentation.evaluate import evaluate_checkpoint

        trained = self.root / "trained"
        train(**self._tiny_run_inputs(), out=trained, lora_rank=8)
        checkpoint = trained / "best.pth"
        data = checkpoint.read_bytes()
        record = read_json(trained / "run.json")
        for issue, reason in (("missing_v", "missing .*v.1.weight"), ("permuted", "contract"),
                              ("wrong_rank", "contract"), ("downgrade", "Legacy v1")):
            with self.subTest(issue=issue):
                saved = torch.load(io.BytesIO(data), weights_only=True)
                if issue == "missing_v":
                    del saved["lora_state_dict"]["blocks.4.attn.qkv"]["v.1.weight"]
                elif issue == "permuted":
                    saved["config"]["category_to_channel"].reverse()
                elif issue == "wrong_rank":
                    saved["config"]["architecture"]["lora_rank"] = 0
                else:
                    saved.update(schema_version=1, kind="frozen_dinov2_semantic_head")
                torch.save(saved, checkpoint)
                # Also refresh the file hash so the inner contract is exercised.
                record["artifact_sha256"]["best.pth"] = sha256(checkpoint)
                write_json(trained / "run.json", record)
                with patch("facade_change.segmentation.evaluate.evaluate") as evaluate, \
                        self.assertRaisesRegex(ValueError, reason):
                    evaluate_checkpoint(trained, self.root / issue, device="cpu")
                evaluate.assert_not_called()
                self.assertFalse((self.root / issue / "metrics.json").exists())

    def _assert_failed_selection(self, out, inputs, name, epoch, reason):
        from facade_change.segmentation.evaluate import evaluate_checkpoint

        record = read_json(out / "run.json")
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error"], reason)
        self.assertIn(name, reason)
        self.assertRegex(reason, rf"epoch {epoch}\b")
        self.assertEqual(read_json(out / "summary.json")["status"], "failed")
        self.assertEqual(record["artifact_sha256"]["summary.json"], sha256(out / "summary.json"))
        for mode, export in (("originals", False), ("robustness", True)):
            destination = out.with_name(out.name + "-" + mode)
            with self.assertRaisesRegex(ValueError, "completed semantic training"):
                evaluate_checkpoint(out, destination, device="cpu", evaluation_mode=mode,
                                    export_probabilities=export)
            self.assertFalse(destination.exists())
        scorer = importlib.import_module("facade_change.methods.2026-10-14_semantic_dino")
        with self.assertRaisesRegex(ValueError, "completed semantic training"):
            scorer.SemanticDINOScorer(training_run=out)
        with self.assertRaises(FileExistsError):
            train(**inputs, out=out)
        self.assertEqual(record, read_json(out / "run.json"))
        return record

    def test_selected_weights_cannot_change_before_reload_or_registration(self):
        from facade_change.segmentation import train as training

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8, seed=42)
        save, finish = training._save_checkpoint, training.finish_record

        def replace_best(path, model, optimizer, epoch, *args, **kwargs):
            result = save(path, model, optimizer, epoch, *args, **kwargs)
            if epoch == 2 and path.name == "last.pth":
                best = path.with_name("best.pth")
                selected = torch.load(best, map_location="cpu", weights_only=True)
                last = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual((selected["epoch"], last["epoch"]), (1, 2))
                if change == "adapters":
                    selected["lora_state_dict"] = last["lora_state_dict"]
                    torch.save(selected, best)
                elif change == "last":
                    best.write_bytes(path.read_bytes())
            return result

        def register(folder, record, status, *args, **kwargs):
            if change == "late" and status != "failed":
                (folder / "best.pth").write_bytes((folder / "last.pth").read_bytes())
            return finish(folder, record, status, *args, **kwargs)

        for change in ("adapters", "last", "late"):
            with self.subTest(change=change):
                out = self.root / change
                with patch.object(training, "_save_checkpoint", replace_best), \
                        patch.object(training, "finish_record", register), \
                        self.assertRaisesRegex(ValueError, "best.pth") as caught:
                    train(**inputs, out=out)
                record = self._assert_failed_selection(out, inputs, "best.pth", 1, str(caught.exception))
                self.assertEqual(record["artifact_sha256"]["best.pth"], sha256(out / "best.pth"))

    def test_changed_or_missing_winning_val_report_blocks_publication(self):
        from facade_change.segmentation import train as training

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8, seed=42)
        save, finish = training._save_checkpoint, training.finish_record
        failed = {}

        def intervene(folder):
            path = folder / "best-val.json"
            winner = read_json(path)
            other = folder / "val-epoch-002.json"
            self.assertEqual(winner, read_json(folder / "val-epoch-001.json"))
            self.assertGreater(winner["primary"]["miou"], read_json(other)["primary"]["miou"])
            witness.append(sha256(folder / "best.pth"))
            if change in ("missing", "removed_during_scan"):
                path.unlink()
            elif change == "counts":
                counts = winner["image_records"][0]["counts"][0]
                counts[0] -= 1
                counts[2] += 1
                write_json(path, winner)
            else:
                path.write_bytes(other.read_bytes())

        def after_last(path, model, optimizer, epoch, *args, **kwargs):
            result = save(path, model, optimizer, epoch, *args, **kwargs)
            if epoch == 2 and path.name == "last.pth" and change in ("epoch", "counts", "missing"):
                intervene(path.parent)
            return result

        def inventory_hash(path):
            if path != out / "best-val.json" or witness:
                return sha256(path)
            if change == "removed_during_scan":
                intervene(out)
            digest = sha256(path)
            if change == "changed_after_hash":
                intervene(out)
            return digest

        def before_inventory(folder, record, status, *args, **kwargs):
            if change == "late" and status == "running":
                self.assertEqual(read_json(folder / "metrics.json"),
                                 read_json(folder / "best-val.json"))
                intervene(folder)
            return finish(folder, record, status, *args, **kwargs)

        for change in ("epoch", "counts", "late", "missing",
                       "removed_during_scan", "changed_after_hash"):
            with self.subTest(change=change):
                out, witness = self.root / change, []
                with patch.object(training, "_save_checkpoint", after_last), \
                        patch("facade_change.io.sha256", inventory_hash), \
                        patch.object(training, "finish_record", before_inventory):
                    try:
                        train(**inputs, out=out)
                    except (ValueError, RuntimeError, FileNotFoundError) as error:
                        reason = str(error)
                    else:
                        reason = None
                self.assertEqual(witness, [sha256(out / "best.pth")])
                record = self._assert_failed_selection(out, inputs, "best-val.json", 1, reason)
                self.assertRegex(record["error"], r"best-val\.json.*epoch 1\b")
                if (out / "metrics.json").exists():
                    self.assertEqual(read_json(out / "metrics.json"),
                                     read_json(out / "val-epoch-001.json"))
                failed[out] = record

        retry = train(**inputs, out=self.root / "retry")
        self.assertEqual((retry["status"], retry["best_epoch"]), ("completed_exploratory", 1))
        for out, record in failed.items():
            self.assertEqual(read_json(out / "run.json"), record)

    def test_selected_files_are_rechecked_after_inventory(self):
        from facade_change.segmentation import train as training

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8)
        frozen = {p: sha256(p) for p in self.root.rglob("*") if p.is_file()}
        other = self.root / "other"
        train(**inputs, seed=10, out=other)
        finish = training.finish_record

        def intervene(folder, record, status, *args, **kwargs):
            finish(folder, record, status, *args, **kwargs)
            if status != "running":
                return
            indexed = read_json(folder / "run.json")
            self.assertEqual(indexed["status"], "running")
            self.assertEqual(indexed["artifact_sha256"][name], sha256(path))
            if name == "best.pth":
                path.write_bytes((other / name).read_bytes())
            elif remove:
                path.unlink()
            else:
                report = read_json(path)
                counts = report["image_records"][0]["counts"][0]
                self.assertEqual(counts, [147, 81, 285])
                counts[:] = [146, 81, 286]
                write_json(path, report)
            digest = sha256(path) if path.exists() else None
            self.assertNotEqual(digest, indexed["artifact_sha256"][name])
            changed.append(digest)

        for seed, epoch, name, remove in (
                (42, 1, "best.pth", False), (42, 1, "metrics.json", False),
                (42, 1, "best-val.json", False), (42, 1, "val-epoch-001.json", False),
                (10, 2, "val-epoch-002.json", True)):
            with self.subTest(name=name):
                out, changed = self.root / ("changed-" + name), []
                path = out / name
                with patch.object(training, "finish_record", intervene), \
                        self.assertRaises(ValueError) as caught:
                    train(**inputs, seed=seed, out=out)
                self.assertEqual(changed, [sha256(path) if path.exists() else None])
                record = self._assert_failed_selection(out, dict(inputs, seed=seed), name,
                                                       epoch, str(caught.exception))
                self.assertEqual(record["artifact_sha256"].get(name), changed[0])

        retry = train(**inputs, seed=10, out=self.root / "retry")
        self.assertEqual((retry["status"], retry["best_epoch"]), ("completed_exploratory", 2))
        self.assertEqual({p: sha256(p) for p in frozen}, frozen)

    def test_selected_file_cannot_change_during_final_reads(self):
        from facade_change.segmentation import train as training

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8, seed=42)
        out = self.root / "during-verification"
        best = out / "best.pth"
        changed = []

        def after_read(path):
            digest = sha256(path)
            if path == best and not changed:
                record = read_json(out / "run.json")
                self.assertEqual(record["status"], "running")
                self.assertEqual(record["artifact_sha256"][best.name], digest)
                best.write_bytes((out / "last.pth").read_bytes())
                changed.append(sha256(best))
                self.assertNotEqual(changed[0], digest)
            return digest

        with patch.object(training, "sha256", after_read), self.assertRaises(ValueError) as caught:
            train(**inputs, out=out)
        self.assertEqual(changed, [sha256(best)])
        self._assert_failed_selection(out, inputs, best.name, 1, str(caught.exception))

    def test_winning_epoch_requires_both_selected_and_indexed_bytes(self):
        from facade_change.segmentation import train as training

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8, seed=10)
        finish = training.finish_record
        name = "val-epoch-002.json"

        def intervene(folder, record, status, *args, **kwargs):
            if status != "running":
                return finish(folder, record, status, *args, **kwargs)
            path = folder / name
            original = path.read_bytes()
            self.assertEqual(original, (folder / "best-val.json").read_bytes())
            # The decoded report, including mIoU, is unchanged.
            path.write_bytes(original + b"\n")
            finish(folder, record, status, *args, **kwargs)
            indexed.append(record["artifact_sha256"][name])
            self.assertEqual(indexed[-1], sha256(path))
            if restore:
                path.write_bytes(original)

        for restore in (False, True):
            with self.subTest(restore=restore):
                out, indexed = self.root / f"restore-{restore}", []
                with patch.object(training, "finish_record", intervene), \
                        self.assertRaises(ValueError) as caught:
                    train(**inputs, out=out)
                self.assertEqual(len(indexed), 1)
                self.assertNotEqual(indexed[0], sha256(out / "best-val.json"))
                self.assertEqual(sha256(out / name) == indexed[0], not restore)
                self._assert_failed_selection(out, inputs, name, 2, str(caught.exception))

    def test_unreadable_selected_file_cannot_prevent_failure_record(self):
        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8, seed=42)
        out = self.root / "unreadable"
        path = out / "metrics.json"
        original_open, blocked = Path.open, []

        def deny_read(target, mode="r", *args, **kwargs):
            if target == path and "r" in mode:
                blocked.append(target)
                raise PermissionError(13, "fixture read denied", str(target))
            return original_open(target, mode, *args, **kwargs)

        with patch.object(Path, "open", deny_read), self.assertRaises(ValueError) as caught:
            train(**inputs, out=out)
        self.assertIn(path, blocked)
        self.assertEqual(sha256(path), sha256(out / "best-val.json"))
        record = self._assert_failed_selection(out, inputs, path.name, 1, str(caught.exception))
        self.assertNotIn(path.name, record["artifact_sha256"])

    def test_selected_epoch_score_and_role_are_checked_on_reload(self):
        inputs = self._tiny_run_inputs()
        save = torch.save

        def wrong_metadata(value, path, **kwargs):
            if path.name == "best.tmp":
                value = dict(value, **{key: wrong})
            save(value, path, **kwargs)

        for key, wrong in (("selection_metric", "unselected_last_epoch"),
                           ("epoch", 2), ("val_miou", .99)):
            with self.subTest(key=key), patch.object(torch, "save", wrong_metadata), \
                    self.assertRaisesRegex(ValueError, "best.pth"):
                train(**inputs, out=self.root / key, lora_rank=8)

    def test_earlier_and_later_val_winners_restore_exact_weights_and_optimizer(self):
        from facade_change.segmentation.evaluate import (
            _checked_run, _load_trained_model, evaluate_checkpoint,
        )

        inputs = dict(self._tiny_run_inputs(), smoke=False, epochs=2, lora_rank=8)
        for seed, epoch in ((42, 1), (10, 2)):
            with self.subTest(seed=seed):
                out = self.root / str(seed)
                summary = train(**inputs, out=out, seed=seed)
                self.assertEqual(summary["best_epoch"], epoch)
                history = read_json(out / "history.json")
                record = read_json(out / "run.json")
                report_name = f"val-epoch-{epoch:03d}.json"
                winner = read_json(out / report_name)
                self.assertEqual(read_json(out / "best-val.json"), winner)
                self.assertEqual(read_json(out / "metrics.json"), winner)
                self.assertEqual(sha256(out / report_name), sha256(out / "best-val.json"))
                self.assertEqual(sha256(out / report_name), sha256(out / "metrics.json"))
                self.assertEqual(read_json(out / "summary.json"), summary)
                self.assertEqual(summary["metrics"], winner["primary"])
                self.assertEqual(summary["best_val_miou"], winner["primary"]["miou"])
                self.assertEqual(history[epoch - 1]["val"], winner["primary"])
                self.assertEqual(max(history, key=lambda row: row["val_miou"])["epoch"], epoch)
                tables = ("per_class.csv", "per_group.csv", "per_building.csv",
                          "per_facade_group.csv")
                for name in tables:
                    self.assertEqual((out / name).read_bytes(),
                                     (out / f"epoch-{epoch:03d}" / "val" / name).read_bytes())
                for name in (report_name, "best-val.json", "metrics.json", "summary.json",
                             "history.json", *tables):
                    self.assertEqual(record["artifact_sha256"][name], sha256(out / name))
                for name, role, selected in (
                        ("best.pth", "val_facade_miou", epoch),
                        ("last.pth", "unselected_last_epoch", 2),
                        ("best-train.pth", "original_train_facade_miou",
                         summary["best_train_epoch"])):
                    self.assertEqual(record["artifact_sha256"][name], sha256(out / name))
                    saved = torch.load(out / name, map_location="cpu", weights_only=True)
                    self.assertEqual((saved["selection_metric"], saved["epoch"]), (role, selected))
                    self.assertEqual(saved["val_miou"], history[selected - 1]["val_miou"])
                    model, _ = _load_trained_model(saved, "cpu")
                    adam = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
                    adam.load_state_dict(saved["optimizer_state_dict"])
                    torch.testing.assert_close(adam.state_dict(), saved["optimizer_state_dict"])
                    if name != "best.pth":
                        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                            _checked_run(out, head_checkpoint=out / name)
                check = self.root / f"val-{seed}"
                result = evaluate_checkpoint(out, check, device="cpu",
                                             evaluation_mode="originals", batch_size=2)
                self.assertEqual(result["splits"]["val"], winner["primary"])
                rescored = read_json(check / "val/metrics.json")
                self.assertEqual(rescored["checkpoint_epoch"], epoch)
                for key in ("image_records", "per_class", "per_group", "per_building",
                            "pixel_pooled_secondary"):
                    self.assertEqual(rescored[key], winner[key])

    def test_detached_features_cannot_silently_train_only_the_head(self):
        from tests.test_segmentation_model import TinyDino

        inputs = self._tiny_run_inputs()
        out = self.root / "detached"
        detached = torch.no_grad()(TinyDino.get_intermediate_layers)
        with patch.object(TinyDino, "get_intermediate_layers", detached), \
                self.assertRaisesRegex(RuntimeError, "Missing gradient"):
            train(**inputs, out=out, lora_rank=8)
        record = read_json(out / "run.json")
        self.assertEqual((record["status"], record["cost"]["optimizer_updates"]), ("failed", 0))
        self.assertFalse((out / "best.pth").exists())

    def test_failed_run_is_preserved_on_fresh_retry(self):
        from facade_change.segmentation import train as training

        inputs = self._tiny_run_inputs()
        failed, retry = self.root / "failed", self.root / "retry"
        save = training._save_checkpoint

        def fail_best(path, *args, **kwargs):
            if path.name == "best.pth":
                raise RuntimeError("simulated write failure")
            save(path, *args, **kwargs)

        with patch.object(training, "_save_checkpoint", fail_best), \
                self.assertRaisesRegex(RuntimeError, "write failure"):
            train(**inputs, out=failed, lora_rank=8)
        record = read_json(failed / "run.json")
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["cost"]["optimizer_updates"], 6)
        self.assertIn("last.pth", record["artifact_sha256"])
        with self.assertRaises(FileExistsError):
            train(**inputs, out=failed, lora_rank=8)
        train(**inputs, out=retry, lora_rank=8)
        self.assertEqual(record, read_json(failed / "run.json"))
        self.assertEqual(record["config_sha256"], read_json(retry / "run.json")["config_sha256"])
        for name, digest in record["artifact_sha256"].items():
            self.assertEqual(sha256(failed / name), digest)
        for key in ("head_state_dict", "lora_state_dict", "optimizer_state_dict"):
            torch.testing.assert_close(*(torch.load(run / "last.pth", weights_only=True)[key]
                                         for run in (failed, retry)))

    def test_real_optimization_best_reload_reports_and_test_isolation(self):
        loaded_models, initial_heads, initial_backbones, read_paths = [], [], [], []
        # Unknown-address singleton photographs stay in TRAIN. Their metrics
        # must not be presented as independent, confirmed facade statistics.
        manifest = read_json(self.dataset / "manifest.json")
        manifest["images"][1].update(building_id=None, view_id=None,
                                     metadata_status="unknown_building",
                                     training_role="auxiliary_semantic_train")
        write_json(self.dataset / "manifest.json", manifest)
        rows = [json.loads(line) for line in (self.dataset / "crops.jsonl").read_text().splitlines()]
        for row in rows:
            if row["image_id"] == 2:
                row.update(building_id=None, view_id=None)
        (self.dataset / "crops.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

        def load_fixture(source, checkpoint, num_classes, device, trust, **options):
            model = FrozenDinoSegmenter(TinyBackbone(), num_classes, **options).to(device)
            loaded_models.append(model)
            initial_heads.append({key: value.clone() for key, value in model.head.state_dict().items()})
            initial_backbones.append({key: value.clone() for key, value in model.backbone.state_dict().items()})
            return model, {"fixture": "TinyBackbone CPU integration", "backbone_frozen": True}

        original_load_rgb = segmentation_data.load_rgb

        def track_rgb(path):
            read_paths.append(Path(path).name)
            self.assertNotEqual(Path(path).name, "image-4.png")
            return original_load_rgb(path)

        augmentations = self.root / "augmentations"
        with patch("facade_change.segmentation.data.load_rgb", side_effect=track_rgb):
            prepared_summary = prepare_augmentations(
                self.dataset, augmentations, cutmix_prob=1., cutout_prob=1.)
        self.assertEqual(prepared_summary["train_originals"], 4)
        self.assertEqual(prepared_summary["train_augmented"], 8)
        self.assertEqual(prepared_summary["val_originals"], 2)
        self.assertEqual(set(read_paths), {"image-1.png", "image-2.png", "image-3.png"})
        sample_reads = []
        original_load = PreparedAugmentations.load

        def track_sample(instance, record):
            sample_reads.append((record["image_id"], record["variant"]))
            return original_load(instance, record)

        out = self.root / "trained"
        # Preparation owns all augmentation and full photograph decoding. This
        # makes an accidental return to on-the-fly training fail immediately.
        with patch("facade_change.segmentation.train.load_model", side_effect=load_fixture), \
                patch.object(PreparedAugmentations, "load", new=track_sample), \
                patch.object(segmentation_data.PreparedData, "load_image",
                             side_effect=AssertionError("training decoded a full photograph")), \
                patch("facade_change.segmentation.data.augment_crop",
                      side_effect=AssertionError("training generated an augmentation")), \
                patch("facade_change.segmentation.prepared.augment_crop",
                      side_effect=AssertionError("training generated an augmentation")), \
                patch("facade_change.segmentation.prepared.cutmix_crop",
                      side_effect=AssertionError("training generated CutMix")), \
                patch("facade_change.segmentation.prepared.cutout_crop",
                      side_effect=AssertionError("training generated CutOut")):
            summary = train(self.dataset, out, source_root=self.source, checkpoint=self.weights,
                            augmentations=augmentations, device="cpu", epochs=2, batch_size=2,
                            learning_rate=.02)
        self.assertEqual(summary["status"], "completed_exploratory")
        self.assertFalse(summary["test_evaluated"])
        self.assertEqual({image_id for image_id, _ in sample_reads}, {1, 2, 3})
        self.assertEqual({variant for _, variant in sample_reads}, {0, 1, 2})
        self.assertFalse(any(image_id == 3 and variant != 0 for image_id, variant in sample_reads))
        config = read_json(out / "config.json")
        self.assertEqual(config["training_image_ids"], [1, 2])
        self.assertEqual(config["validation_image_ids"], [3])
        self.assertEqual(config["category_to_channel"], [
            {"category_id": 3, "channel": 0}, {"category_id": 9, "channel": 1},
            {"category_id": 11, "channel": 2},
        ])
        model = loaded_models[0]
        self.assertTrue(any(not torch.equal(initial_heads[0][key], value)
                            for key, value in model.head.state_dict().items()))
        self.assertTrue(all(torch.equal(initial_backbones[0][key], value)
                            for key, value in model.backbone.state_dict().items()))
        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        best = torch.load(out / "best.pth", map_location="cpu", weights_only=True)
        last = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(best["epoch"], summary["best_epoch"])
        self.assertEqual(best["val_miou"], summary["best_val_miou"])
        for key, value in model.head.state_dict().items():
            torch.testing.assert_close(value, best["head_state_dict"][key])
        metrics = read_json(out / "metrics.json")
        self.assertEqual(metrics["primary"]["miou"], best["val_miou"])
        self.assertEqual(metrics["primary"], read_json(out / "best-val.json")["primary"])
        self.assertEqual(len(read_json(out / "history.json")), 2)
        for split, image_ids in (("train", {1, 2}), ("val", {3})):
            for epoch in (1, 2):
                epoch_metrics = read_json(out / f"{split}-epoch-{epoch:03d}.json")
                self.assertEqual({row["image_id"] for row in epoch_metrics["image_records"]}, image_ids)
                for key in ("f1", "miou", "precision", "recall", "loss"):
                    value = epoch_metrics["primary"][key]
                    self.assertIsNotNone(value, (split, epoch, key))
                    self.assertTrue(np.isfinite(value), (split, epoch, key))
                self.assertEqual(epoch_metrics["primary"]["building_count"], 1)
                if split == "train":
                    self.assertEqual(epoch_metrics["auxiliary_image_average"]["image_count"], 1)
                    self.assertEqual(epoch_metrics["per_auxiliary_image"][0]["image_id"], 2)
                per_group = {row["name"]: row for row in epoch_metrics["per_group"]}
                self.assertEqual(set(per_group), {"structural_damage", "repairs"})
                for group in per_group.values():
                    self.assertTrue(all(key in group for key in ("f1", "miou", "precision", "recall", "loss")))
                for record in epoch_metrics["image_records"]:
                    # TRAIN diagnostics also score original native pixels once,
                    # never three cached variants or overlapping crop duplicates.
                    np.testing.assert_array_equal(
                        np.asarray(record["counts"])[:, [0, 2]].sum(axis=1),
                        [18 * 24, 20 * 25, 8 * 12],
                    )
                    self.assertIn("group_counts", record)
                    self.assertIn("loss_stats", record)
                    # Group union merges the overlapping CRACK/DELAMINATION
                    # positives before counting, instead of summing classes.
                    np.testing.assert_array_equal(
                        np.asarray(record["group_counts"])[:, [0, 2]].sum(axis=1), [492, 500])
                    self.assertEqual(record["loss_stats"]["valid_pixels"], 782)
        self.assertEqual([row["image_id"] for row in metrics["image_records"]], [3])
        np.testing.assert_array_equal(
            np.asarray(metrics["image_records"][0]["counts"])[:, [0, 2]].sum(axis=1),
            [18 * 24, 20 * 25, 8 * 12],
        )
        for name in ("gallery.html", "per_class.csv", "per_building.csv", "run.json"):
            self.assertTrue((out / name).is_file(), name)
        self.assertEqual(len(list((out / "previews").glob("*-class-*.jpg"))), 3)
        record = read_json(out / "run.json")
        self.assertEqual(record["status"], "completed_exploratory")
        self.assertEqual(record["artifact_sha256"]["best.pth"], sha256(out / "best.pth"))

    def test_sparse_train_eval_independent_best_checkpoints_and_no_extra_forward(self):
        import importlib
        training_module = importlib.import_module("facade_change.segmentation.train")
        augmentations = self.root / "cadence-augmentations"
        prepare_augmentations(self.dataset, augmentations)
        calls, reports, heads = [], {"train": 0, "val": 0}, {}

        def fixture(source, checkpoint, classes, device, trust, **options):
            model = FrozenDinoSegmenter(TinyBackbone(), classes, **options).to(device)
            model.register_forward_hook(lambda module, args, output: calls.append(module.training))
            return model, {"fixture": "cadence", "backbone_frozen": True}

        original_evaluate = training_module.evaluate

        def selected_reports(model, *args, **kwargs):
            report = original_evaluate(model, *args, **kwargs)
            split = kwargs["split"]
            reports[split] += 1
            # Deliberately distinct maxima prove that the TRAIN file is not a
            # renamed copy of the VAL checkpoint. Scores here are fixture-only.
            scores = {"val": [.2, .3, .9, .5, .4], "train": [.8, .5, .4]}
            report["primary"]["miou"] = scores[split][reports[split] - 1]
            if (split == "val" and reports[split] == 3) or (split == "train" and reports[split] == 1):
                heads[split] = {key: value.clone() for key, value in model.head.state_dict().items()}
            return report

        out = self.root / "cadence-training"
        with patch.object(training_module, "load_model", side_effect=fixture), \
                patch.object(training_module, "evaluate", side_effect=selected_reports):
            summary = train(self.dataset, out, augmentations=augmentations,
                            source_root=self.source, checkpoint=self.weights, device="cpu",
                            epochs=5, batch_size=2, train_eval_fraction=.4)
        self.assertEqual(reports, {"train": 3, "val": 5})
        self.assertEqual(sum(calls), 30)  # 12 fixed samples / batch 2 * 5 epochs.
        self.assertEqual(len(calls), 41)  # 5 VAL + 3 * 2 TRAIN original image batches.
        self.assertEqual(summary["train_eval_epochs"], [2, 4, 5])
        self.assertEqual(summary["best_epoch"], 3)
        self.assertEqual(summary["best_train_epoch"], 2)
        for filename, split, expected_epoch in (("best.pth", "val", 3), ("best-train.pth", "train", 2)):
            saved = torch.load(out / filename, map_location="cpu", weights_only=True)
            self.assertEqual(saved["epoch"], expected_epoch)
            for key, value in saved["head_state_dict"].items():
                torch.testing.assert_close(value, heads[split][key])
        train_best = torch.load(out / "best-train.pth", map_location="cpu", weights_only=True)
        self.assertEqual(train_best["train_miou"], .8)
        self.assertEqual(read_json(out / "best-train.json")["primary"]["miou"], .8)
        self.assertEqual(read_json(out / "metrics.json")["primary"]["miou"], .9)
        self.assertFalse(read_json(out / "train-at-best-val.json")["evaluated"])
        for epoch, entry in enumerate(read_json(out / "history.json"), 1):
            evaluated = epoch in {2, 4, 5}
            self.assertEqual(entry["train_evaluated"], evaluated)
            self.assertEqual((out / f"train-epoch-{epoch:03d}.json").exists(), evaluated)
            self.assertTrue((out / f"val-epoch-{epoch:03d}.json").is_file())
            online = read_json(out / f"train-online-epoch-{epoch:03d}.json")
            self.assertTrue(online["diagnostic_only"])
            self.assertEqual(online["samples"], 12)
            if not evaluated:
                self.assertIsNone(entry["train_miou"])
        for split in ("train", "val"):
            self.assertTrue((out / f"best-{split}" / "gallery.html").is_file())

    def test_frozen_robustness_export_parity_and_checkpoint_guards(self):
        from facade_change.methods.dinov2 import _source_provenance
        from facade_change.segmentation.evaluate import evaluate_checkpoint

        def fixture(source, checkpoint, trust):
            # Recreate identical frozen weights on each load; only saved head changes.
            with torch.random.fork_rng():
                torch.manual_seed(93)
                model = TinyBackbone()
            return model, {"sources": _source_provenance(source),
                           "checkpoint": {"sha256": sha256(checkpoint)}, "backbone_frozen": True}

        augmentations = self.root / "robustness-augmentations"
        prepare_augmentations(self.dataset, augmentations)
        trained = self.root / "robustness-training"
        with patch("facade_change.methods.dinov2._load_dino", side_effect=fixture):
            train(self.dataset, trained, augmentations=augmentations, source_root=self.source,
                  checkpoint=self.weights, device="cpu", epochs=1, batch_size=2)
        out = self.root / "robustness-report"
        with patch("facade_change.methods.dinov2._load_dino", side_effect=fixture), \
                patch.object(segmentation_data.PreparedData, "load_image",
                             side_effect=AssertionError("evaluator must reuse cached originals")):
            result = evaluate_checkpoint(trained, out, device="cpu", batch_size=2,
                                         export_probabilities=True)
        original = read_json(out / "original" / "metrics.json")
        trained_metrics = read_json(trained / "metrics.json")
        self.assertEqual(original["primary"], trained_metrics["primary"])
        self.assertEqual(original["image_records"], trained_metrics["image_records"])
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(len(result["conditions"]), 7)
        self.assertEqual(result["exported_crops"], 14)
        exported = [json.loads(line) for line in (out / "probabilities.jsonl").read_text().splitlines()]
        self.assertEqual({row["image_id"] for row in exported}, {3})
        for row in exported:
            with np.load(out / row["path"], allow_pickle=False) as arrays:
                self.assertEqual(arrays["probabilities"].shape, (3, 32, 32))
                self.assertEqual(arrays["targets"].dtype, bool)
                self.assertEqual(arrays["valid"].dtype, bool)
                self.assertTrue(np.isfinite(arrays["mean_bernoulli_entropy"]).all())
                self.assertTrue((arrays["mean_bernoulli_entropy"] >= 0).all())
                self.assertTrue((arrays["mean_bernoulli_entropy"] <= 1).all())
        shift = read_json(out / "translation" / "metrics.json")["image_records"][0]
        reference = read_json(out / "translation_reference" / "metrics.json")["image_records"][0]
        self.assertEqual(shift["loss_stats"]["valid_pixels"], reference["loss_stats"]["valid_pixels"])
        np.testing.assert_array_equal(np.array(shift["counts"])[:, [0, 2]].sum(1),
                                      np.array(reference["counts"])[:, [0, 2]].sum(1))
        comparisons = read_json(out / "comparisons.json")
        self.assertEqual(comparisons["translation"]["baseline"], "translation_reference")
        self.assertEqual(comparisons["original"]["primary"]["miou"], 0)
        self.assertIsNotNone(comparisons["original"]["per_class"][0]["iou"])
        record_path = trained / "run.json"
        original_record = read_json(record_path)
        record = dict(original_record, status="running")
        write_json(record_path, record)
        with patch("facade_change.segmentation.evaluate.gpu_preflight") as gpu:
            with self.assertRaisesRegex(ValueError, "completed semantic training"):
                evaluate_checkpoint(trained, self.root / "invalid-active", device="cpu")
            gpu.assert_not_called()
        write_json(record_path, original_record)
        with (trained / "best.pth").open("ab") as stream:
            stream.write(b"changed")
        with patch("facade_change.segmentation.evaluate.gpu_preflight") as gpu:
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                evaluate_checkpoint(trained, self.root / "invalid-hash", device="cpu")
            gpu.assert_not_called()

    def test_original_evaluation_test_opt_in_native_galleries_and_frozen_metrics(self):
        from facade_change.methods.dinov2 import _source_provenance
        from facade_change.segmentation.evaluate import evaluate_checkpoint

        # Make TEST accessible and annotated before freezing preparation hashes.
        rgb = np.zeros((32, 35, 3), dtype=np.uint8)
        rgb[..., 0] = np.arange(35, dtype=np.uint8)[None] * 5
        rgb[..., 1] = np.arange(32, dtype=np.uint8)[:, None] * 5
        rgb[..., 2] = 130
        Image.fromarray(rgb).save(self.dataset / "image-4.png")
        # Transparent native pixels are not the same as unannotated opaque ones.
        val_path = self.dataset / "image-3.png"
        with Image.open(val_path) as original:
            val_rgb = np.array(original)
        alpha = np.full((32, 35, 1), 255, np.uint8)
        alpha[:, -3:] = 0
        Image.fromarray(np.concatenate([val_rgb, alpha], axis=2)).save(val_path)
        manifest = read_json(self.dataset / "manifest.json")
        manifest["images"][2]["sha256"] = sha256(val_path)
        write_json(self.dataset / "manifest.json", manifest)
        rows = [json.loads(line) for line in (self.dataset / "crops.jsonl").read_text().splitlines()]
        for row in rows:
            if row["image_id"] == 3:
                row["image_sha256"] = sha256(val_path)
        (self.dataset / "crops.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        coco = read_json(self.dataset / "coco.json")
        coco["annotations"] = [row for row in coco["annotations"] if row["image_id"] != 4]
        coco["annotations"].append({"id": 999, "image_id": 4, "category_id": 3,
                                    "segmentation": [[2, 2, 20, 2, 20, 26, 2, 26]]})
        write_json(self.dataset / "coco.json", coco)
        config = read_json(self.dataset / "dataset.json")
        config["source_coco_sha256"] = sha256(self.dataset / "coco.json")
        write_json(self.dataset / "dataset.json", config)
        with self.assertRaisesRegex(ValueError, "only distinct train/val"):
            segmentation_data.PreparedData(self.dataset, splits=("test",))

        calls = []
        def fixture(source, checkpoint, trust):
            with torch.random.fork_rng():
                torch.manual_seed(93)
                model = TinyBackbone()
            model.project.register_forward_hook(lambda module, args, output: calls.append(len(args[0])))
            return model, {"sources": _source_provenance(source),
                           "checkpoint": {"sha256": sha256(checkpoint)}, "backbone_frozen": True}

        augmentations, trained = self.root / "original-augmentations", self.root / "original-training"
        prepare_augmentations(self.dataset, augmentations)
        with patch("facade_change.methods.dinov2._load_dino", side_effect=fixture):
            train(self.dataset, trained, augmentations=augmentations, source_root=self.source,
                  checkpoint=self.weights, device="cpu", epochs=1, batch_size=2)
        original_load = segmentation_data.PreparedData.load_image
        loads = []
        def test_only(reader, image_id):
            self.assertEqual(image_id, 4, "TRAIN/VAL must reuse cached originals")
            loads.append(image_id)
            return original_load(reader, image_id)

        calls.clear()
        with patch("facade_change.methods.dinov2._load_dino", side_effect=fixture), \
                patch.object(segmentation_data.PreparedData, "load_image", side_effect=test_only, autospec=True):
            result = evaluate_checkpoint(trained, self.root / "original-report", device="cpu", batch_size=2,
                                         evaluation_mode="originals", splits=["test", "val", "train"])
        out = Path(result["out"])
        self.assertEqual(result["images"], {"test": 1, "val": 1, "train": 2})
        self.assertEqual(sum(calls), 8)  # Every native crop once, no gallery inference pass.
        self.assertEqual(result["images_visualized"], 4)
        self.assertTrue(result["test_evaluated"])
        self.assertTrue(result["test_rgb_loaded"])
        self.assertTrue(result["test_annotations_rasterized"])
        self.assertEqual(set(loads), {4})
        self.assertEqual(read_json(out / "val" / "metrics.json")["primary"],
                         read_json(trained / "metrics.json")["primary"])
        for split in ("test", "val", "train"):
            self.assertTrue((out / split / "gallery.html").is_file())
            self.assertTrue((out / split / "per_class.csv").is_file())
            for path in (out / split / "photos").glob("*/masks.npz"):
                with np.load(path, allow_pickle=False) as masks:
                    self.assertEqual(masks["target_bits"].shape, (32, 35))
                    self.assertEqual(masks["prediction_bits"].dtype, np.uint16)
                    if split == "val":
                        self.assertTrue(masks["prediction_valid"][:, :-3].all())
                        self.assertFalse(masks["prediction_valid"][:, -3:].any())
                    if split != "test":
                        self.assertTrue(((masks["target_bits"] & 1 != 0)
                                         & (masks["target_bits"] & 2 != 0)).any())
                for name in ("original.png", "gt-masks.png", "predicted-masks.png"):
                    with Image.open(path.parent / name) as panel:
                        self.assertEqual(panel.size, (35, 32))
        self.assertEqual(len(list(out.glob("*/photos/*/masks.npz"))), 4)
        self.assertTrue((out / "gallery.html").is_file())
        self.assertEqual(read_json(out / "config.json")["head_sha256"], sha256(trained / "best.pth"))

        # Originals with its default VAL-only scope must not open TEST.
        with patch("facade_change.methods.dinov2._load_dino", side_effect=fixture), \
                patch.object(segmentation_data.PreparedData, "load_image",
                             side_effect=AssertionError("VAL original cache only")):
            result = evaluate_checkpoint(trained, self.root / "original-val-only", device="cpu",
                                         evaluation_mode="originals")
        self.assertFalse(result["test_evaluated"])
        self.assertEqual(result["images"], {"val": 1})
        with patch("facade_change.segmentation.evaluate.gpu_preflight") as gpu:
            for splits in (["test", "test"], [], ["unrecognised"]):
                with self.assertRaisesRegex(ValueError, "distinct nonempty"):
                    evaluate_checkpoint(trained, self.root / "invalid-originals", device="cpu",
                                        evaluation_mode="originals", splits=splits)
            with self.assertRaisesRegex(ValueError, "VAL-only"):
                evaluate_checkpoint(trained, self.root / "invalid-robustness", splits=["test"])
            gpu.assert_not_called()

    def test_prepare_only_cli_needs_no_model_and_legacy_crop_budget_is_rejected(self):
        out = self.root / "cli-augmentations"
        command = [sys.executable, "-m", "facade_change.segmentation", "--dataset", str(self.dataset)]
        result = subprocess.run(command + ["--prepare-only", "--out", str(out)],
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["train_originals"], 4)
        self.assertEqual(summary["train_augmented"], 8)
        self.assertEqual(summary["val_originals"], 2)
        self.assertFalse(summary["test_rgb_loaded"])
        self.assertFalse(summary["test_annotations_rasterized"])
        config = read_json(out / "config.json")
        self.assertEqual(config["policy"]["cutmix_prob"], .25)
        self.assertEqual(config["policy"]["cutout_prob"], .125)
        rejected = subprocess.run(command + ["--crops-per-image", "4"],
                                  text=True, capture_output=True, timeout=30)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("unrecognized arguments", rejected.stderr)
        self.assertIn("--crops-per-image", rejected.stderr)


@unittest.skipUnless(HAS_TORCH, "optional torch dependency unavailable")
class RobustnessTransformTests(unittest.TestCase):
    def test_evaluation_cli_rejects_explicit_training_options_and_accepts_only_runtime_overrides(self):
        from facade_change.segmentation.__main__ import main
        base = ["facade_change.segmentation", "--evaluate-run", "completed-training"]
        forbidden = {"--dataset": "dataset", "--prepare-only": None,
                     "--reuse-augmentations": "cache", "--class-groups": "groups.json",
                     "--methods-config": "methods.json", "--source-root": "dino",
                     "--checkpoint": "weights.pth", "--trust-checkpoint": None,
                     "--epochs": "20", "--learning-rate": "0.001", "--seed": "42",
                     "--cutmix-prob": "0.25", "--cutout-prob": "0.125",
                     "--train-eval-fraction": "0.2", "--head": "linear", "--lora-rank": "0"}
        with patch("facade_change.segmentation.evaluate.evaluate_checkpoint",
                   return_value={"out": "report"}) as evaluate:
            for option, value in forbidden.items():
                spellings = [[option]] if value is None else [[option, value], [f"{option}={value}"]]
                for suffix in spellings:
                    with self.subTest(suffix=suffix), patch.object(sys, "argv", base + suffix):
                        error = io.StringIO()
                        with redirect_stderr(error), self.assertRaises(SystemExit) as stopped:
                            main()
                        self.assertEqual(stopped.exception.code, 2)
                        self.assertIn("incompatible options", error.getvalue())
                        self.assertIn(option, error.getvalue())
                        evaluate.assert_not_called()
            with patch.object(sys, "argv", base + ["--check=weights.pth"]):
                error = io.StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn("unrecognized arguments", error.getvalue())
                evaluate.assert_not_called()
            # Default training values must not prevent evaluation, and all
            # supported execution/cache overrides must reach the evaluator.
            for suffix, expected in [([], {"augmentations": None, "device": "cuda:0", "batch_size": 4,
                                          "export_probabilities": False, "smoke": False, "no_amp": False}),
                                     (["--augmentations=cache", "--device=cpu", "--batch-size=2", "--smoke",
                                       "--no-amp", "--export-probabilities"],
                                      {"augmentations": "cache", "device": "cpu", "batch_size": 2,
                                       "export_probabilities": True, "smoke": True, "no_amp": True})]:
                with self.subTest(suffix=suffix), patch.object(sys, "argv", base + ["--out=report"] + suffix):
                    with redirect_stdout(io.StringIO()):
                        main()
                    evaluate.assert_called_once_with("completed-training", "report", **expected)
                    evaluate.reset_mock()
            with patch.object(sys, "argv", base + ["--out=originals", "--evaluation-mode", "originals",
                                                    "--splits", "test", "val", "train"]):
                with redirect_stdout(io.StringIO()):
                    main()
                self.assertEqual(evaluate.call_args.kwargs["evaluation_mode"], "originals")
                self.assertEqual(evaluate.call_args.kwargs["splits"], ["test", "val", "train"])
                evaluate.reset_mock()

    def test_photometry_is_label_independent_and_translation_pairs_masks(self):
        from types import SimpleNamespace
        from facade_change.segmentation.evaluate import CONDITIONS, ConditionCrops, _shift, bernoulli_entropy
        rows = make_grid(16, 16, 16, [0], [0])
        row = rows[0]
        rgb = np.full((16, 16, 3), 128, np.uint8)
        target = np.zeros((2, 16, 16), bool)
        target[0, 2:8, 3:9] = True
        target[1, 4:10, 5:11] = True
        valid = target.any(axis=0)
        data = SimpleNamespace(crop_size=16, crops_by_image={1: rows},
                               images={1: {"split": "val", "width": 16, "height": 16}})
        prepared = SimpleNamespace(original_crop=lambda image_id, crop: (rgb, target, valid))
        for condition in CONDITIONS[1:5]:
            wrapper = ConditionCrops(prepared, data, condition)
            first = wrapper.original_crop(1, row)
            second = wrapper.original_crop(1, row)
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(first[1], target)
            np.testing.assert_array_equal(first[2], valid)
            # Unannotated pixels also receive the photometric transform.
            self.assertTrue(np.any(first[0][~valid] != rgb[~valid]))
        reference = ConditionCrops(prepared, data, CONDITIONS[-2]).original_crop(1, row)
        translated = ConditionCrops(prepared, data, CONDITIONS[-1]).original_crop(1, row)
        np.testing.assert_array_equal(_shift(reference[2], 1, -1), translated[2])
        np.testing.assert_array_equal(_shift(target.transpose(1, 2, 0), 1, -1).transpose(2, 0, 1), translated[1])
        self.assertEqual(int(reference[2].sum()), int(translated[2].sum()))
        self.assertTrue((translated[1][0] & translated[1][1]).any())
        np.testing.assert_array_equal(bernoulli_entropy(np.array([[[0., .5, 1.]], [[1., .5, 0.]]])),
                                      [[0., 1., 0.]])


class SegQueueTests(unittest.TestCase):
    def test_estimate_counts_train_val_and_single_worker_load(self):
        timer = importlib.import_module("facade_change.2026-12-29_seg_time")
        history = [dict(seconds=23, train_seconds=10, evaluation_seconds=dict(train=8, val=5), train_evaluated=True)]
        size = dict(train_originals=128, train_augmented=256, val_originals=64)
        self.assertEqual(timer.fit_projection(history, size, 20, 192, 25), 2 + 20 * (20 + 10) + 5 * 16)
        self.assertEqual(timer.image_projection([12, 2, 2], 46, 10), 102)
        self.assertEqual(timer.image_projection([12, 12, 12], 46), 552)

    def test_estimate_full_and_verified_resume_on_native_val(self):
        from types import SimpleNamespace
        from contextlib import ExitStack
        full = importlib.import_module("facade_change.2026-12-29_seg_full")
        seg, s1 = full.seg, full.s1
        images = {k: dict(image_id=k, split="val", building_id="a" if k < 4 else "b", width=k + 1,
                          height=2, metadata_status="reviewed") for k in range(1, 5)}
        categories = [dict(id=11, name="CRACK")]
        data = SimpleNamespace(categories=categories, images=images, coco_background=True,
                               metadata=dict(sha256={"split": "v1"}, category_to_channel=[dict(category_id=11, channel=0)]))

        def load(key):
            self.assertIn(key, images)
            rgb = np.full((2, key + 1, 3), key, np.uint8)
            truth = np.ones(rgb.shape[:2], np.uint16)
            return rgb, truth, truth != 0, truth != 0

        data.supervised_image = load
        data.image_ids = lambda split: list(images) if split == "val" else []
        check = dict(status="resources_checked", preflight={}, plan="S1", kind="sam3", head=categories,
                     vocabulary=[dict(name="CRACK", prompts=["crack"])], variant="domain", spatial_protocol="whole",
                     score_kind="confidence", decision_rule="native", confidence=.5)

        def preflight(data, image, out, config, *args, **kwargs):
            config["selection"] = dict(image_id=None, valid_mask=None, split="val", coco_background=True)
            return {"sam3": check}, None, None

        def predict(pool, check, rgb, *args, **kwargs):
            self.assertTrue(kwargs["keep_worker"])
            score = np.ones((1, *rgb.shape[:2]), dtype=np.float32)
            if rgb[0, 0, 0] == 4:
                score.fill(0)
            return (dict(scores=score, predictions=score > .5, covered=np.ones(rgb.shape[:2], bool)),
                    dict(method_metadata={}, class_names=["CRACK"], init_seconds=0., elapsed_seconds=.01,
                         request_elapsed_seconds=.01, peak_memory_bytes=12))

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(seg, "PreparedData", return_value=data))
            stack.enter_context(patch.object(seg.settings, "resolve", side_effect=lambda *a: dict(segmenters={"lposs_stock": {}})))
            stack.enter_context(patch.object(seg, "frame_checks", side_effect=preflight))
            infer = stack.enter_context(patch.object(s1, "_native_prediction", side_effect=predict))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            argv = ["--root", tmp, "--methods", "sam3"]
            root = Path(tmp) / "pipeline_full/segmentation"
            self.assertEqual(seg.main([*argv, "--estimate"]), 0)
            self.assertEqual(infer.call_count, 3)
            probe = next(root.glob("*-estimate"))
            self.assertGreater(read_json(probe / full.timing.TIMING)["estimated_full_seconds"], 0)
            with self.assertRaises(SystemExit):
                seg.main([*argv, "--full", "--resume-from", probe.name])
            self.assertEqual(seg.main([*argv, "--full"]), 0)
            self.assertEqual(infer.call_count, 7)
            first = next(root.glob("*-full"))
            self.assertTrue(read_json(first / full.timing.TIMING)["estimate_from"])
            summary = read_json(first / full.REPORT)
            self.assertEqual(summary["methods"][0]["miou"], .5)
            self.assertFalse(summary["test_used"])
            self.assertEqual(seg.main([*argv, "--full", "--resume-from", first.name]), 0)
            self.assertEqual(infer.call_count, 7)
            frame = first / "frames/sam3/000001"
            (frame / "metrics.json").write_text("{}")
            self.assertEqual(seg.main([*argv, "--full", "--resume-from", first.name]), 0)
            self.assertEqual(infer.call_count, 8)


class ClipComparisonTests(unittest.TestCase):
    def test_exact_tied_ap_and_building_weighting(self):
        study = importlib.import_module("facade_change.2026-12-29_clip_protocol")
        cuts = np.array([.1, .2, .3])
        a = study.curve(np.array([.2, .2, .1]), np.array([True, False, True]), cuts)
        b = study.curve(np.repeat(.3, 10), np.ones(10, bool), cuts)
        c = study.curve(np.array([.1, .1]), np.zeros(2, bool), cuts)
        self.assertAlmostEqual(a["ap"], (.5 + 2 / 3) / 2)
        result, _ = study.reduce_class(dict(a=a, b=b, c=c), cuts, select=True)
        self.assertAlmostEqual(result["ap"], (a["ap"] + 1) / 2)
        self.assertAlmostEqual(result["f1"], .9)
        self.assertAlmostEqual(result["fpr_empty"], 1.)
        self.assertIsNone(study.reduce_class(dict(c=c), cuts, select=True)[0]["threshold"])
        with self.assertRaises(ValueError):
            study.reduce_class(dict(a=a), cuts, select=False)

    def test_six_variants_share_two_fits_and_replay_raw_scores(self):
        from types import SimpleNamespace

        seg = importlib.import_module("facade_change.2026-12-29_seg_all")
        study, s1 = seg.clip_study, seg.s1
        self.assertEqual(len(seg.METHODS), 26)
        self.assertEqual(set(seg.requested(study.METHODS)) & seg.HEADS.keys(), set(seg.CLIP_HEADS))
        self.assertIn("maskclip_ft_depth1", seg.requested(["lposs_ft_depth1"]))
        rgb = np.zeros((2, 2, 3), np.uint8)
        packed = np.array([[1, 0], [1, 0]], np.uint16)
        mask = np.array([[1, 1], [1, 0]], bool)
        categories = [dict(id=11, name="CRACK")]
        data = SimpleNamespace(categories=categories, coco_background=True, metadata=dict(sha256={"split": "v1"}),
                               images={7: dict(metadata_status="reviewed", building_id="house1")},
                               image_ids=lambda split: [7], supervised_image=lambda _: (rgb, packed, mask, mask))
        train = {h: dict(training_run=h, checkpoint_sha256=h) for h in seg.CLIP_HEADS}
        run = dict(clip_split="val", training=train, source_sha256={"source": "1"}, categories=categories,
                   category_to_channel=[dict(category_id=11, channel=0)], config=dict(selection=dict(image_id="7")))
        selection = dict(lposs_ft_run="maskclip_ft", lposs_ft_depth1_run="maskclip_ft_depth1")
        config = dict(selection=selection, segmenters=dict(lposs_stock=dict(kind="stock_lposs", source_root=".")))
        checks = {}
        for _, name, kind in s1._comparison_methods(selection):
            if name not in study.METHODS:
                continue
            cfg = s1._clip_spec(config, kind, data.metadata)
            files = dict(clip_checkpoint="clip", model_config="yaml", dino_checkpoint="dino")
            if "training_run" in cfg:
                files["best.pth"] = dict(sha256=cfg["training_run"])
            assets = dict(config=cfg, files=files, sources=dict(dino="1"))
            checks[name] = dict(status="resources_checked", preflight=assets, training_smoke=False,
                                head=categories, vocabulary=[dict(name="CRACK", prompts=["crack"])],
                                kind=kind, spatial_protocol="tiles", score_kind=s1.SCORES[kind],
                                decision_rule="native", confidence=.5)
        self.assertEqual(set(checks), set(study.METHODS))

        def fake(pool, check, *args, **kwargs):
            cfg = check["preflight"]["config"]
            meta = dict(mode=s1.adapters.CLIP_MODES[cfg["kind"]], tiling=cfg["tiling"],
                        checkpoint_sha256=cfg.get("training_run"))
            score = np.array([[[.5, .25], [.4, .9]]], np.float32)
            if meta["mode"] == "lposs":
                score = -score
            arrays = {study.RAW: score, "scores": np.zeros_like(score), "covered": np.ones_like(mask),
                      "predictions": np.zeros_like(score, dtype=bool)}
            return arrays, dict(method_metadata=meta, class_names=["CRACK"])

        with tempfile.TemporaryDirectory() as folder, patch.object(s1, "_native_prediction", side_effect=fake) as infer:
            out = Path(folder)
            cache = s1.Cache(out / "cache")
            first = study.compare(out, run, data, checks, cache=cache, smoke=False)
            self.assertEqual(infer.call_count, 6)
            self.assertEqual(first["summary"][0]["ap"], 1.)
            self.assertLess(first["summary"][1]["ap"], 1.)
            second = study.compare(out, run, data, checks, cache=s1.Cache(out / "cache"),
                                   smoke=False, previous=first)
            self.assertEqual(first, second)
            self.assertEqual(infer.call_count, 6)
            # The full queue stores native S1 archives under individual frame directories.
            directories = {}
            for method, check in checks.items():
                target = out / "frames" / method
                native = s1.Cache(target / "cache")
                arrays, meta = fake(None, check)
                recorded = s1._save_native(check, arrays, meta, native, dict(run, rgb_sha256=s1.hash_array(rgb)))
                write_json(target / "run.json", dict(status="completed"))
                directories[method] = {"7": dict(path=str(target), sha256=sha256(target / "run.json"),
                                                  archive_sha256=recorded["artifact_sha256"])}
            queued = dict(run, native_clip_frames=directories)
            streamed = study.compare(out, queued, data, checks, cache=None, smoke=False)
            self.assertEqual(streamed["summary"], first["summary"])
            self.assertEqual(infer.call_count, 6)
            directories["maskclip_stock"]["7"]["archive_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "Изменились оценки"):
                study.compare(out, queued, data, checks, cache=None, smoke=False, previous=streamed)
            self.assertEqual(infer.call_count, 6)
            write_json(out / "run.json", dict(run, status="completed_smoke", diagnostic_only=True))
            with self.assertRaises(ValueError):
                study.read_lock(out)
            write_json(out / "run.json", dict(run, status="completed", diagnostic_only=False))
            locked = study.read_lock(out)
            run["clip_split"] = "test"
            data.images[7]["building_id"] = "house2"
            packed[:] = 1 - packed
            test = study.compare(out, run, data, checks, cache=cache, smoke=False, locked=locked)
            self.assertEqual(first["thresholds"], test["thresholds"])
            self.assertEqual(test["summary"][0]["f1"], 0.)
            checks["lposs_ft_depth1"]["preflight"]["files"]["best.pth"]["sha256"] = "old"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                study.compare(out, run, data, checks, cache=cache, smoke=False, locked=locked)


if __name__ == "__main__":
    unittest.main()
