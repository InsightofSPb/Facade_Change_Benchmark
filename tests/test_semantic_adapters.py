"""Contracts that do not load pretrained models or require a GPU."""
import copy
import csv
import importlib.util
import io
import json
import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from facade_change.segmentation import model_recipe
from facade_change.segmentation.data import PreparedData
from facade_change.segmentation.metrics import aggregate_metrics, confusion_counts
from scripts.real_eval import semantic_adapters as adapters
from scripts.real_eval import semantic_routes as routes
from scripts.real_eval.robustness_common import atomic_json, digest, read_json, sha256
from scripts.real_eval.semantic_cache import Cache, hash_array

s1 = importlib.import_module('scripts.real_eval.2026-12-16_s1_check')


VOCAB = [
    {"name": "CRACK", "prompts": ["crack", "wall crack"], "group": "target"},
    {"name": "WINDOW", "prompts": ["window"], "group": "object"},
]


class MutableProcessor:
    """Mimics SAM3 in-place state/output storage; earlier arrays may be reused."""
    def __init__(self):
        self.reset_count = 0
        self.seen = []
        self.buffer = np.zeros((1, 1, 2, 3), np.float32)
        self.confidence = np.zeros(1, np.float32)
        self.boxes = np.zeros((1, 4), np.float32)

    def reset_all_prompts(self, state):
        self.reset_count += 1
        state.pop("prompt", None)
        for key in ("scores", "masks_logits", "boxes"):
            state.pop(key, None)

    def set_text_prompt(self, prompt, state):
        if "prompt" in state:
            raise AssertionError("prompts were not reset")
        self.seen.append(prompt)
        state["prompt"] = prompt
        values = {"crack": (.2, .8), "wall crack": (.9, .5), "window": (.7, .6)}
        probability, score = values[prompt]
        self.buffer.fill(probability)
        self.confidence.fill(score)
        self.boxes[:] = [0, 0, 3, 2]
        state.update(masks_logits=self.buffer, scores=self.confidence, boxes=self.boxes)
        return state


class SemanticAdaptersTests(unittest.TestCase):
    def test_module_has_no_torch_import(self):
        # Execute the module with a guard: model frameworks must remain lazy.
        original = __import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "sam3", "open_clip", "mmcv"}:
                raise AssertionError("Model framework imported at module load: " + name)
            return original(name, *args, **kwargs)
        spec = importlib.util.spec_from_file_location("lazy_semantic_adapters", adapters.__file__)
        with patch("builtins.__import__", side_effect=guarded):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))

    def test_sam3_preserves_instances_before_state_reuse(self):
        processor = MutableProcessor()
        state = {"backbone_out": {"image_features": "retained"}}
        result = adapters.sam3_queries(processor, state, VOCAB, (2, 3))
        extra = result["extra_arrays"]
        np.testing.assert_allclose(extra["instance_probabilities"][:, 0, 0], [.2, .9, .7])
        np.testing.assert_allclose(extra["instance_scores"], [.8, .5, .6])
        np.testing.assert_allclose(result["scores"][:, 0, 0], [.45, .42])
        np.testing.assert_array_equal(extra["instance_class_indices"], [0, 0, 1])
        np.testing.assert_array_equal(extra["instance_prompt_indices"], [0, 1, 2])
        self.assertEqual(processor.reset_count, 4)
        self.assertNotIn("prompt", state)
        self.assertIn("backbone_out", state)
        self.assertFalse(extra["instance_masks"][0].any())
        self.assertTrue(extra["instance_masks"][1].all())

    def test_sam3_extra_queries_do_not_change_target_scores(self):
        narrow = adapters.sam3_queries(MutableProcessor(), {}, VOCAB[:1], (2, 3))
        extended = adapters.sam3_queries(MutableProcessor(), {}, VOCAB, (2, 3))
        np.testing.assert_array_equal(narrow["scores"][0], extended["scores"][0])

    def test_bad_geometric_response_clears_processor_state(self):
        processor = MutableProcessor()
        state = {}
        batch = dict(confidence=.5, boxes=[dict(channel=0, name='CRACK', xyxy=[2, 1, 3, 2])])

        def malformed(box, label, state):
            state['prompt'] = box
            return dict(scores=np.ones(1), masks_logits=np.ones((1, 1, 3, 2)),
                        boxes=np.zeros((1, 4)))

        processor.add_geometric_prompt = malformed
        with self.assertRaisesRegex(ValueError, 'native RGB grid'):
            adapters.sam3_box_queries(processor, state, VOCAB, (2, 3), batch)
        self.assertNotIn('prompt', state)
        self.assertFalse(processor.seen)

    def test_sam3_rejects_actual_logits_misnamed_probability(self):
        processor = MutableProcessor()
        native = processor.set_text_prompt
        def bad(prompt, state):
            result = native(prompt, state)
            result["masks_logits"].fill(-2)
            return result
        processor.set_text_prompt = bad
        with self.assertRaisesRegex(ValueError, "not probabilities"):
            adapters.sam3_queries(processor, {}, VOCAB, (2, 3))

    def test_sam3_no_instances_preserves_class_shape(self):
        class EmptyProcessor(MutableProcessor):
            def set_text_prompt(self, prompt, state):
                return {"scores": np.empty(0), "masks_logits": np.empty((0, 1, 2, 3)), "boxes": np.empty((0, 4))}
        result = adapters.sam3_queries(EmptyProcessor(), {}, VOCAB, (2, 3))
        self.assertEqual(result["scores"].shape, (2, 2, 3))
        self.assertEqual(result["extra_arrays"]["instance_masks"].shape, (0, 2, 3))
        self.assertEqual(float(result["scores"].sum()), 0)

    def test_native_probabilities_never_renormalized(self):
        source = np.array([[[.2]], [[.3]]], np.float32)
        output = adapters.validate_prediction({"scores": source.copy(), "class_names": ["a", "b"]}, (1, 1))
        np.testing.assert_array_equal(output["scores"], source)
        with self.assertRaises(ValueError):
            adapters.validate_prediction({"scores": source * 10, "class_names": ["a", "b"]}, (1, 1))

    def test_bfloat16_tensors_convert_to_float_before_numpy(self):
        class Tensor:
            converted = False
            def detach(self):
                return self
            def is_floating_point(self):
                return True
            def float(self):
                self.converted = True
                return self
            def cpu(self):
                return self
            def numpy(self):
                if not self.converted:
                    raise TypeError("BFloat16 has no native NumPy dtype")
                return np.asarray([.25], np.float32)
        np.testing.assert_array_equal(adapters._numpy(Tensor()), [.25])

    def test_remote_clip_model_configuration_is_rejected(self):
        self.assertEqual(adapters._local_clip_architecture("ViT-B-16"), "ViT-B-16")
        with self.assertRaisesRegex(ValueError, "remote model configs"):
            adapters._local_clip_architecture("hf-hub:laion/some-model")

    def test_stock_softmax_explicit_scale_and_stable_extremes(self):
        raw = np.array([[[.01]], [[.02]]], np.float32)
        low = adapters.softmax_scores(raw, 1)
        high = adapters.softmax_scores(raw, 100)
        self.assertGreater(high[1, 0, 0], low[1, 0, 0])
        np.testing.assert_allclose(high.sum(0), 1)
        np.testing.assert_allclose(adapters.softmax_scores(raw + 1000, 100).sum(0), 1)
        with self.assertRaises(ValueError):
            adapters.softmax_scores(raw, 0)

    def test_checkpoint_filter_only_drops_dormant_dino(self):
        state = {"base_model.clip_backbone.backbone.weight": 1,
                 "base_model.clip_backbone.decode_head.class_embeddings": 2,
                 "base_model.dino_encoder.weight": 3, "unexpected": 4}
        retained, omitted = adapters.semantic_checkpoint_state(state)
        self.assertEqual(omitted, ["base_model.dino_encoder.weight"])
        self.assertIn("unexpected", retained)  # strict loader must reject this.
        self.assertIn("base_model.clip_backbone.decode_head.class_embeddings", retained)
        with self.assertRaises(ValueError):
            adapters.semantic_checkpoint_state({"weight": 1})

    def test_preflight_hashes_without_loading_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "sam3.pt"
            checkpoint.write_bytes(b"not a torch pickle; must not load")
            with patch.object(importlib.util, "find_spec", return_value=None):
                result = adapters.preflight({"kind": "sam3", "checkpoint": str(checkpoint)})
            self.assertTrue(result["ok"], result["errors"])
            self.assertEqual(len(result["files"]["checkpoint"]["sha256"]), 64)
            before = result["files"]["checkpoint"]["sha256"]
            checkpoint.write_bytes(b"changed checkpoint content")
            with patch.object(importlib.util, "find_spec", return_value=None):
                after = adapters.preflight({"kind": "sam3", "checkpoint": str(checkpoint)})
            self.assertNotEqual(before, after["files"]["checkpoint"]["sha256"])

    def test_sam3_only_detector_subtree_from_merged_checkpoint(self):
        state = {"detector.backbone.weight": 1, "tracker.weight": 2}
        self.assertEqual(adapters.sam3_image_state(state), {"backbone.weight": 1})
        self.assertEqual(adapters.sam3_image_state({"backbone.weight": 3}), {"backbone.weight": 3})
        with self.assertRaises(ValueError):
            adapters.sam3_image_state({})

    def test_sam3_omits_only_inactive_interactive_neck_and_keeps_strict_loading(self):
        from unittest.mock import Mock
        active = {'backbone.vision_backbone.convs.0.conv_1x1.weight': np.ones((2, 2)),
                  'segmentation_head.weight': np.ones((2, 2))}
        extra = 'backbone.vision_backbone.sam2_convs.0.conv_1x1.weight'
        merged = {'detector.' + key: value for key, value in active.items()}
        merged['detector.' + extra] = np.zeros((2, 2))
        merged['tracker.weight'] = np.zeros((1,))
        model = Mock()
        model.inst_interactive_predictor = None
        model.state_dict.return_value = active
        metadata = adapters.load_sam3_image_state(model, merged)
        model.load_state_dict.assert_called_once_with(active, strict=True)
        self.assertEqual(metadata['omitted_inactive_keys'], [extra])
        self.assertEqual(metadata['loaded_keys'], len(active))
        self.assertIn('detector.' + extra, merged)  # Checkpoint mapping is not mutated.

        # A broad sam2_convs-prefix filter would silently accept both cases.
        for key, value in ((extra, np.zeros((3, 3))),
                           ('backbone.vision_backbone.sam2_convs.unknown.weight', np.zeros((2, 2)))):
            model.reset_mock()
            model.load_state_dict.side_effect = RuntimeError('unexpected key')
            invalid = {**active, key: value}
            with self.assertRaisesRegex(RuntimeError, 'unexpected key'):
                adapters.load_sam3_image_state(model, invalid)
            model.load_state_dict.assert_called_once_with(invalid, strict=True)

    def test_sam3_active_interactive_branch_and_unknown_keys_are_not_filtered(self):
        from unittest.mock import Mock
        active = 'backbone.vision_backbone.sam2_convs.0.conv_1x1.weight'
        unknown = 'backbone.vision_backbone.sam2_convs.unknown.weight'
        model = Mock()
        model.inst_interactive_predictor = None
        model.state_dict.return_value = {active: 1}
        state = {active: 1, unknown: 2, 'unexpected_image_head.weight': 3}
        metadata = adapters.load_sam3_image_state(model, state)
        model.load_state_dict.assert_called_once_with(state, strict=True)
        self.assertEqual(metadata['omitted_inactive_keys'], [])

    def test_sam3_required_state_errors_propagate(self):
        from unittest.mock import Mock
        for state in ({'other.weight': 1}, {'required.weight': np.zeros((3,))}):
            model = Mock()
            model.state_dict.return_value = {'required.weight': np.zeros((2,))}
            model.load_state_dict.side_effect = RuntimeError('missing key or shape mismatch')
            with self.assertRaisesRegex(RuntimeError, 'missing key or shape mismatch'):
                adapters.load_sam3_image_state(model, state)
            model.load_state_dict.assert_called_once_with(state, strict=True)

    def test_legacy_torch_loader_requires_explicit_trust_and_never_hides_other_errors(self):
        from unittest.mock import Mock
        legacy = Mock()
        legacy.load.side_effect = TypeError("unexpected keyword argument 'weights_only'")
        with self.assertRaisesRegex(RuntimeError, 'trust_checkpoint:true'):
            adapters._load_tensors(legacy, 'local.pth')
        self.assertEqual(legacy.load.call_count, 1)
        legacy.reset_mock()
        legacy.load.side_effect = [TypeError("unexpected keyword argument 'weights_only'"), {'weight': 1}]
        self.assertEqual(adapters._load_tensors(legacy, 'local.pth', trust_checkpoint=True), {'weight': 1})
        self.assertEqual(legacy.load.call_args_list[-1].kwargs, {'map_location': 'cpu'})
        legacy.load.side_effect = TypeError('unrelated error')
        with self.assertRaisesRegex(TypeError, 'unrelated error'):
            adapters._load_tensors(legacy, 'local.pth', trust_checkpoint=True)

    def test_auto_rejects_missing_or_ambiguous_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "Downloads are disabled"):
                adapters._one_local("auto", "weights", [])
            (root / "a").write_text("a")
            (root / "b").write_text("b")
            with self.assertRaisesRegex(FileNotFoundError, "auto candidates"):
                adapters._one_local("auto", "weights", [root / "a", root / "b"])


class SingleFrameTests(unittest.TestCase):
    def setUp(self):
        self.config = s1.synthetic_config()
        self.frame = s1._fixture(self.config)
        self.rgb = self.frame['rgb']
        self.ontology = digest([self.config['categories'], self.config['category_to_channel']])

    def predict(self, index=0, predictor=None):
        return s1.state(self.rgb, self.config['prompts'][index],
                        predictor or (s1.proposals if index else s1.direct),
                        self.config, hash_array(self.rgb))

    def test_exact_native_rgb_and_single_frame_counts(self):
        early = np.zeros((8, 12, 3), np.uint8)
        early[1, 2] = 127
        late = early.copy()
        late[2:4, 6:8] = 255
        late[3, 6], late[4, 4] = 0, 255
        np.testing.assert_array_equal(self.frame['reference'], early)
        np.testing.assert_array_equal(self.rgb, late)
        np.testing.assert_array_equal(self.frame['source_to_reference'], np.eye(3))
        packed = np.ones(early.shape[:2], np.uint16)
        packed[1, 1], packed[1, 2] = 0, 3
        np.testing.assert_array_equal(self.frame['reference_bits'], packed)
        packed[2:4, 6:8] = 3
        np.testing.assert_array_equal(self.frame['packed'], packed)
        arrays, metadata = self.predict()
        expected = np.zeros((2, 8, 12), np.float32)
        expected[0] = .9
        expected[1, 1, 2] = expected[1, 2:4, 6:8] = .8
        np.testing.assert_array_equal(arrays['scores'], expected)
        self.assertTrue(arrays['predictions'][:, 1, 2].all())
        # Destroy the earlier frame's support, including its known labels.
        for key in ('reference_bits', 'reference_geometry', 'reference_visible'):
            self.frame[key].fill(0)
        rows, masks = s1.evaluate(arrays, metadata, self.frame, self.config, self.ontology)
        self.assertEqual([self.frame['geometry'].sum(), masks['support'].sum(),
                          masks['valid'].sum()], [88, 84, 83])
        self.assertTrue(masks['valid'][3, 6])  # black pixel
        self.assertFalse(masks['valid'][1, 1])
        targets = np.stack([(packed & i) != 0 for i in (1, 2)])
        counts = confusion_counts(arrays['predictions'], targets, masks['valid'])
        np.testing.assert_array_equal(counts, [[83, 0, 0], [3, 0, 0]])
        baseline = aggregate_metrics([dict(image_id=2, building_id='a', counts=counts)],
                                     self.config['categories'])['per_building'][0]['classes']
        fields = ('tp', 'fp', 'fn', 'f1', 'iou')
        self.assertEqual([[r[k] for k in fields] for r in rows], [[r[k] for k in fields] for r in baseline])

    def test_prepared_data_unsorted_export_matches_fixture(self):
        from PIL import Image
        from pycocotools import mask

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.fromarray(self.rgb).save(root / 'rgb.png')
            row = dict(image_id=2, split='val', building_id='a', view_id='front',
                       width=12, height=8, image_path='rgb.png', metadata_status='reviewed',
                       sha256=sha256(root / 'rgb.png'))
            annotations = []
            for bit, category in [(1, 17), (2, 42)]:
                bits = (self.frame['packed'] & bit) != 0
                rle = mask.encode(np.asfortranarray(bits, dtype=np.uint8))
                rle['counts'] = rle['counts'].decode('ascii')
                annotations.append(dict(id=bit, category_id=category, image_id=2, segmentation=rle))
            atomic_json(root / 'coco.json', dict(categories=self.config['categories'][::-1],
                        images=[dict(id=2, width=12, height=8)], annotations=annotations))
            atomic_json(root / 'manifest.json', dict(images=[row]))
            atomic_json(root / 'split.json', dict(building_assignments={'a': 'val'}))
            crop = dict(row, crop_id='all', image_sha256=row['sha256'], x=0, y=0, pad_right=0, pad_bottom=4)
            (root / 'crops.jsonl').write_text(json.dumps(crop) + '\n')
            dataset = dict(kind='semantic_crop_index', crop_size=12, source_coco='coco.json',
                           manifest='manifest.json', split='split.json', crops='crops.jsonl')
            atomic_json(root / 'dataset.json', dataset)
            data = PreparedData(root, splits=('val',))
            rgb, packed, _ = data.load_image(2)
            self.assertEqual(data.metadata['category_to_channel'], self.config['category_to_channel'])
            np.testing.assert_array_equal(rgb, self.rgb)
            np.testing.assert_array_equal(packed, self.frame['packed'])

    def test_prompt_isolation_score_contract_and_independent_order(self):
        def spy(rgb, prompt):
            self.assertEqual(prompt, {'mode': 'fixed'})
            self.assertFalse(np.shares_memory(rgb, self.rgb))
            rgb[:] = 0
            return s1.direct(rgb, prompt)

        before = self.rgb.copy()
        self.predict(predictor=spy)
        np.testing.assert_array_equal(self.rgb, before)
        good = s1.direct(self.rgb, {})
        for changes in (dict(class_names=['DEFECT', 'ELEMENT']),
                        dict(score_kind='vocabulary_softmax_uncalibrated'),
                        dict(scores=good['scores'].astype(float)), dict(scores=good['scores'][:, :-1]),
                        dict(scores=good['scores'] * np.nan), dict(scores=good['scores'] * 2)):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.predict(predictor=lambda rgb, prompt: dict(good, **changes))
        for prompt in (dict(mode='fixed', target='defect'),
                       dict(mode='ovd_box', text='detail', box=[1, 2, 3, 4]),
                       dict(mode='ovd_box', text='detail', examples=[2]), dict(mode='gt_box')):
            self.config['prompts'][0] = prompt
            with self.assertRaises(ValueError):
                self.predict(predictor=spy)
        with self.assertRaisesRegex(ValueError, 'RGB hash'):
            s1.state(self.rgb, {}, spy, self.config, 'bad')
        with self.assertRaisesRegex(ValueError, 'uint8'):
            s1.state(self.rgb.astype(float), {}, spy, self.config, 'bad')

    def test_ontology_bit_limit_unsupported_and_unknown(self):
        arrays, metadata = self.predict()
        with self.assertRaisesRegex(ValueError, 'Ontology hash'):
            s1.evaluate(arrays, metadata, self.frame, self.config, 'bad')
        cfg = copy.deepcopy(self.config)
        cfg['category_to_channel'][0]['channel'], cfg['category_to_channel'][1]['channel'] = 1, 0
        swapped = digest([cfg['categories'], cfg['category_to_channel']])
        with self.assertRaisesRegex(ValueError, 'category ID/name/channel'):
            s1.evaluate(arrays, metadata, self.frame, cfg, swapped)
        self.frame['packed'][0, 0] = 4
        with self.assertRaisesRegex(ValueError, 'bits'):
            s1.evaluate(arrays, metadata, self.frame, self.config, self.ontology)
        self.frame['packed'].fill(0)
        rows, _ = s1.evaluate(arrays, metadata, self.frame, self.config, self.ontology)
        for row in rows:
            self.assertEqual(row['status'], 'no_evaluable_pixels')
            self.assertIsNone(row['f1'])
            self.assertIsNone(row['iou'])
        self.config['categories'].append(dict(id=67, name='UNSEEN'))
        self.config['category_to_channel'].append(dict(category_id=67, channel=2))
        ontology = digest([self.config['categories'], self.config['category_to_channel']])
        rows, _ = s1.evaluate(arrays, metadata, self.frame, self.config, ontology)
        self.assertEqual(rows[-1]['status'], 'unsupported_class')
        self.assertIsNone(rows[-1]['fn'])
        self.assertEqual(metadata['class_names'], ['ELEMENT', 'DEFECT'])
        with self.assertRaisesRegex(ValueError, '16'):
            s1._fixture(dict(self.config, categories=[dict(id=i, name=str(i)) for i in range(17)]))

    def test_predicted_regions_round_trip_and_empty_coverage(self):
        lp, meta = self.predict(1)
        self.assertEqual(meta['prompt']['mode'], 'lposs_component')
        np.testing.assert_array_equal(lp['extra__component'], self.rgb[..., 0] > 0)
        np.testing.assert_allclose(lp['extra__proposal_scores'].sum(axis=0), 1)
        np.testing.assert_array_equal(lp['extra__boxes'][0], [6, 2, 8, 4])
        self.assertTrue(lp['covered'][3, 6])
        self.assertEqual(lp['scores'][0, 3, 6], 0.)
        ovd, _ = self.predict(2)
        np.testing.assert_array_equal(ovd['extra__boxes'] * 2, ovd['extra__detector_boxes'])
        np.testing.assert_array_equal(ovd['extra__boxes'], [[2, 1, 3, 2], [4, 2, 8, 5]])
        self.assertTrue(ovd['predictions'][:, 2, 6].all())
        self.assertFalse(ovd['predictions'][:, 0, 0].any())
        with patch.object(s1, '_ovd', return_value=[[0, 0, 16, 10], [4, 2, 16, 10]]):
            overlap, info = self.predict(2)
        rows, _ = s1.evaluate(overlap, info, self.frame, self.config, self.ontology)
        self.assertEqual(overlap['covered'].sum(), 40)
        self.assertEqual([r['valid_pixels'] for r in rows], [83, 83])
        self.assertEqual(rows[1]['tp'], 1)
        with patch.object(s1, '_ovd', return_value=[[3, 1, 7, 5]]):
            odd, _ = self.predict(2)
            np.testing.assert_array_equal(odd['extra__boxes'], [[1, 0, 4, 3]])
        with patch.object(s1, '_ovd', return_value=[[0, 0, 25, 16]]):
            with self.assertRaisesRegex(ValueError, 'detector grid'):
                self.predict(2)
        with patch.object(s1, '_refine', side_effect=AssertionError):
            empty, info = self.predict(3)
        rows, _ = s1.evaluate(empty, info, self.frame, self.config, self.ontology)
        self.assertFalse(empty['covered'].any())
        self.assertFalse(empty['predictions'].any())
        self.assertEqual([r['fn'] for r in rows], [83, 3])
        self.assertEqual([r['iou'] for r in rows], [0., 0.])

    def test_empty_proposals_stay_negative_at_zero_and_default_confidence(self):
        prompt = dict(mode='ovd_box', text='absent')
        for confidence in (0., .5):
            with self.subTest(confidence=confidence):
                config = dict(self.config, confidence=confidence)
                arrays, info = s1.state(self.rgb, prompt, s1.proposals, config,
                                        hash_array(self.rgb))
                rows, masks = s1.evaluate(arrays, info, self.frame, config, self.ontology)
                self.assertFalse(arrays['covered'].any())
                self.assertEqual(arrays['predictions'].sum(), 0)
                self.assertEqual(masks['valid'].sum(), 83)
                self.assertEqual([[r['tp'], r['fp'], r['fn']] for r in rows],
                                 [[0, 0, 83], [0, 0, 3]])

    def test_zero_confidence_keeps_covered_zeros_and_uncovered_misses(self):
        self.config['confidence'] = 0.
        fixed, _ = self.predict()
        self.assertTrue(fixed['covered'].all())
        self.assertTrue(fixed['predictions'].all())
        arrays, info = self.predict(2)
        rows, masks = s1.evaluate(arrays, info, self.frame, self.config, self.ontology)
        covered = arrays['covered']
        self.assertEqual(covered.sum(), 13)
        scores = s1.proposals(self.rgb, info['prompt'])['scores']
        np.testing.assert_array_equal(arrays['scores'], scores)
        self.assertTrue((scores[:, covered] == 0).any())
        np.testing.assert_array_equal(arrays['predictions'][:, covered], scores[:, covered] >= 0.)
        self.assertFalse(arrays['predictions'][:, ~covered].any())
        self.assertEqual(masks['valid'].sum(), 83)
        self.assertEqual(rows[0]['fn'], 72)  # Only 11 known ELEMENT pixels are covered.

    def test_feature_grid_and_native_vocabulary_competition(self):
        names = ['BACKGROUND', 'DEFECT']
        self.config['head'] = [dict(head='legacy', channel=i, name=n) for i, n in enumerate(names)]
        self.config['score_kind'] = 'native_exclusive_probability'
        features = np.zeros((3, 8, 12), np.float32)

        def fixed(rgb, prompt):
            scores = np.full((2, 8, 12), .5, np.float32)
            return dict(scores=scores, score_kind='native_exclusive_probability',
                        extra_arrays=dict(features=features), class_names=names)

        arrays, info = self.predict(predictor=fixed)
        self.assertEqual(info['features'], dict(available=True, shape=[3, 8, 12], grid='native_rgb'))
        self.assertTrue(arrays['predictions'][0].all())
        self.assertFalse(arrays['predictions'][1].any())
        rows, _ = s1.evaluate(arrays, info, self.frame, self.config, self.ontology)
        self.assertEqual(rows[0]['status'], 'unsupported_class')
        self.assertEqual(rows[1]['fn'], 3)
        features = features[:, :, 1:]
        with self.assertRaisesRegex(ValueError, 'features'):
            self.predict(predictor=fixed)

    def test_query_buildings_excluded_only_from_few_shot(self):
        pool, frozen = self.config['support_pool'], self.config['pool_sha256']
        query = dict(pool[0], image_id=99, building_id='query', view_id='view-99', sha256='f' * 64)
        control = s1.support_plan(pool, frozen)
        for target, expected in ((query, [3, 4, 5, 6]),
                                 (dict(query, split='val'), [3, 4, 5, 6]),
                                 (dict(query, building_id=' TRAIN-3 '), [4, 5, 6])):
            with self.subTest(building=target['building_id'], split=target['split']):
                targets = [target]
                before = copy.deepcopy((pool, targets))
                plan = s1.support_plan(pool, frozen, targets)
                self.assertEqual((pool, targets), before)
                self.assertEqual(plan['available'], len(expected))
                self.assertEqual(plan['few_shot'], [
                    dict(requested=1, selected=expected[:1], status='available'),
                    dict(requested=5, selected=expected, status='insufficient')])
                self.assertEqual(plan['training_buildings'], control['training_buildings'])
        with self.assertRaisesRegex(ValueError, 'reviewed'):
            s1.support_plan(pool, frozen, [dict(query, building_id=' TRAIN-3 ', split='val')])
        with self.assertRaisesRegex(ValueError, 'image_id'):
            s1.support_plan(pool, frozen, [dict(query, source_image_id=3)])

    def test_train_pool_immutability_groups_and_nested_budgets(self):
        pool = self.config['support_pool']
        pool.append(dict(pool[0], image_id=11, building_id=' TRAIN-3 ', source_image_id=3))
        frozen = digest(pool)
        plan = s1.support_plan(pool, frozen)
        self.assertEqual(plan['available'], 4)
        one, five = plan['few_shot']
        self.assertEqual(one['selected'], [3])
        self.assertEqual(five['selected'], [3, 4, 5, 6])
        self.assertEqual(five['status'], 'insufficient')
        splits = plan['training_buildings']
        self.assertEqual(splits['25'], splits['50'][:1])
        self.assertEqual(splits['50'], splits['100'][:2])
        with self.assertRaisesRegex(ValueError, 'changed'):
            s1.support_plan(pool[::-1], frozen)
        for changes in (dict(split='val'), dict(split='test'), dict(building_id=None),
                        dict(view_id='other', building_id='alias')):
            changed = pool[:-1] + [dict(pool[-1], **changes)]
            with self.assertRaises(ValueError):
                s1.support_plan(changed, digest(changed))
        with self.assertRaises(ValueError):
            s1.support_plan(pool, frozen, [dict(pool[0], split='val', image_id=1234)])
        changed = pool[:-1] + [dict(pool[-1], sha256='d' * 64, building_id='alias', view_id='crop')]
        with self.assertRaisesRegex(ValueError, 'image_id'):
            s1.support_plan(changed, digest(changed))


class SingleFrameCommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *args):
        with patch.object(routes, 'Runner', side_effect=AssertionError), \
                patch.object(adapters, 'make_segmenter', side_effect=AssertionError), \
                patch.object(routes.night_common, 'load_prepared', side_effect=AssertionError), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return routes.main(['s1-check', *map(str, args)])

    def test_exclusive_modes_and_no_overwrite(self):
        out = self.root / 'out'
        for args in ([], ['--preflight'], ['--synthetic', '--config', 'unused'],
                     ['--synthetic', '--preflight'], ['--synthetic', '--smoke-first']):
            with self.assertRaises(SystemExit):
                self.cli('--out', out, *args)
        self.assertFalse(out.exists())
        out.mkdir()
        self.assertEqual(self.cli('--out', out, '--synthetic'), 2)
        self.assertEqual(list(out.iterdir()), [])

    def test_repeated_synthetic_numerical_parity_and_artifact_chain(self):
        def read(out):
            self.assertEqual(self.cli('--out', out, '--synthetic'), 0)
            run = read_json(out / 'run.json')
            self.assertEqual(run['status'], 'completed')
            self.assertEqual(run['config_revision'], digest(read_json(out / 'resolved_config.json')))
            self.assertEqual(run['records'], 4)
            self.assertEqual(run['task'], 'S1-001')
            self.assertGreaterEqual(run['elapsed_seconds'], 0)
            self.assertEqual(run['dataset_provenance']['pixels'],
                             dict(total=96, geometry=88, visible=84, known=83))
            for path, checksum in run['artifact_sha256'].items():
                self.assertEqual(sha256(out / path), checksum)
            cache = Cache(out / 'cache')
            values = []
            for key in [run['input_cache_key'], *run['units']]:
                marker = read_json(cache.root / 'records' / (key + '.json'))
                arrays, verified = cache.get(marker['spec'])
                self.assertEqual(marker, verified)
                values.append({k: hash_array(a) for k, a in arrays.items()})
                if key == run['input_cache_key']:
                    continue
                unit = read_json(out / 'units' / (key + '.json'))
                self.assertEqual(unit['artifact_sha256'], sha256(unit['cache_artifact']))
                self.assertEqual(marker['spec']['input_cache_key'], run['input_cache_key'])
                self.assertEqual(unit['rgb_sha256'], values[0]['rgb'])
                self.assertEqual(arrays['scores'].dtype, np.float32)
                self.assertEqual(arrays['scores'].shape, (2, 8, 12))
                self.assertEqual(arrays['valid'].sum(), 83)
                self.assertFalse(unit['features']['available'])
                values.append(unit['metrics'])
            self.assertEqual(unit['reason'], 'no_proposals')
            with (out / 'per_unit.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 8)
            return values

        self.assertEqual(read(self.root / 'first'), read(self.root / 'second'))

    def test_preflight_separates_registration_missing_paths_and_partial_sam(self):
        config, out = self.root / 'config.json', self.root / 'out'
        stub = self.root / 'stub.pt'
        stub.write_bytes(b'only synthetic bytes')
        atomic_json(config, dict(change_methods={'semantic_dino': {}}, prepared='do-not-open',
                    segmenters=dict(baseline=dict(kind='dino_semantic', training_run=None),
                                    missing=dict(kind='sam3', checkpoint=str(self.root / 'missing/absent.pt')),
                                    partial=dict(kind='sam3', checkpoint=str(stub)),
                                    future=dict(kind='yoloe'))))
        original = sha256(config)
        with patch.object(importlib.util, 'find_spec', return_value=None):
            self.assertEqual(self.cli('--preflight', '--config', config, '--out', out), 2)
        self.assertEqual(sha256(config), original)
        run, report = read_json(out / 'run.json'), read_json(out / 'preflight.json')
        self.assertFalse(run['inference_performed'])
        self.assertEqual(run['status'], 'blocked')
        self.assertFalse((out / 'cache').exists())
        self.assertFalse((out / 'metrics.json').exists())
        checks = report['segmenters']
        self.assertIn('training_run', checks['baseline']['reason'])
        self.assertIn('missing/absent.pt', checks['missing']['reason'])
        self.assertEqual(checks['future']['status'], 'not_implemented')
        self.assertTrue(checks['partial']['preflight']['ok'])
        self.assertEqual(checks['partial']['status'], 'registered')
        self.assertIn('worker', checks['partial']['reason'])
        self.assertEqual(checks['partial']['preflight']['files']['checkpoint']['sha256'], sha256(stub))
        rows = report['availability']
        self.assertEqual({r['plan'] for r in rows}, {f'S1.{i}' for i in range(14)} | {'S1.set', 'S1.spatial'})
        self.assertTrue(all(r['scientific_result'] is None for r in rows))
        self.assertEqual(len({r['control'] for r in rows if r['plan'] == 'S1.13'}), 2)
        self.assertEqual(len([r for r in rows if r['plan'] == 'S1.8']), 2)
        self.assertEqual([r['same_as_s1_1'] for r in rows if r['plan'] == 'S1.0'], [None])
        self.assertNotIn('yoloe', adapters.KINDS)

    @staticmethod
    def write_head(root, categories, **extra):
        source = root / 'source'
        (source / 'dinov2').mkdir(parents=True)
        for path in ('hubconf.py', 'dinov2/__init__.py'):
            (source / path).write_text('raise AssertionError("no imports")')
        for path in ('best.pth', 'base.bin'):
            (root / path).write_bytes(path.encode())
        mapping = [dict(category_id=c['id'], channel=i) for i, c in enumerate(categories)]
        training = dict(categories=categories, category_to_channel=mapping,
                        checkpoint=str(root / 'base.bin'), source_root=str(source), **extra)
        model = dict(head='BatchNorm2d + Conv2d(kernel_size=1)', num_classes=2,
                     backbone='dinov2_vits14', backbone_frozen=True,
                     features='last_four_normalized_intermediate_patch_maps',
                     prediction='independent sigmoid probabilities; fixed threshold 0.5',
                     input_preparation='ImageNet normalization; bottom/right reflect padding to 14 '
                                       '(replicate for tiny dimensions)',
                     output_preparation='bilinear logits to padded RGB grid, then remove padding',
                     checkpoint=dict(sha256=sha256(root / 'base.bin')),
                     sources=s1._source_provenance(source))
        atomic_json(root / 'config.json', training)
        atomic_json(root / 'summary.json', dict(best_epoch=1))
        artifacts = {p: sha256(root / p) for p in ('best.pth', 'summary.json', 'config.json')}
        atomic_json(root / 'run.json', dict(config=training, model=model, kind='dino_semantic_training',
                                            status='completed_smoke', artifact_sha256=artifacts))

    def test_head_provenance_alias_processing_and_changed_bytes(self):
        root = self.root
        self.write_head(root, s1.synthetic_config()['categories'])
        spec = dict(kind='semantic_dino', confidence=.5, training_run=str(root), crop_size=12, crop_stride=8)
        config = root / 'semantic.json'
        atomic_json(config, dict(segmenters=dict(baseline=spec), change_methods=dict(semantic_dino={})))
        out = root / 'out'
        self.assertEqual(self.cli('--preflight', '--config', config, '--out', out), 0)
        result = read_json(out / 'preflight.json')
        self.assertEqual(list(result['segmenters']), ['baseline'])
        check = result['segmenters']['baseline']
        self.assertEqual(check['kind'], 'dino_semantic')
        self.assertEqual(check['status'], 'resources_checked')
        self.assertIsNone(check['compatible'])
        self.assertFalse(check['weights_loaded'])
        self.assertTrue(check['origin']['same_as_s1_1'])
        self.assertEqual(check['origin']['class_names'], ['ELEMENT', 'DEFECT'])
        duplicates = dict(segmenters=dict(original=spec, other=dict(spec, kind='dino_semantic')))
        report = s1.inventory(duplicates, routes.variants, routes.vocabulary_key)
        self.assertEqual(report['segmenters']['other']['alias_of'], 'original')
        self.assertEqual(len([r for r in report['availability'] if r['plan'] == 'S1.0']), 1)
        spec.pop('crop_stride')
        report = s1.inventory(dict(segmenters=dict(model=spec)), routes.variants, routes.vocabulary_key)
        self.assertIsNone(report['segmenters']['model']['origin']['same_as_s1_1'])
        (root / 'best.pth').write_bytes(b'wrong')
        self.assertEqual(self.cli('--preflight', '--config', config, '--out', root / 'changed'), 2)
        self.assertIn('hash mismatch', read_json(root / 'changed/preflight.json')['blocked']['baseline'])

    def test_stock_lposs_requires_dino_hubconf_without_executing_it(self):
        from scripts.real_eval.semantic_config import STOCK_REQUIRED_FILES

        root = self.root.resolve()
        for name in (*STOCK_REQUIRED_FILES, 'configs/stock_lposs.yaml', 'clip.bin', 'dino.pth',
                     'dino/utils.py', 'dino/vision_transformer.py'):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture')
        hub = root / 'dino/hubconf.py'
        spec = dict(kind='stock_lposs', source_root=str(root), variants=['domain'],
                    clip_checkpoint=str(root / 'clip.bin'), dino_checkpoint=str(root / 'dino.pth'),
                    dino_source_root=str(hub.parent), cache_home=str(root))
        config = root / 'config.json'
        atomic_json(config, dict(segmenters=dict(lposs=spec), vocabularies=dict(domain=VOCAB)))
        for present in (False, True):
            with self.subTest(present=present):
                if present:
                    hub.write_text('raise AssertionError()')
                out = root / ('present' if present else 'missing')
                code = self.cli('--preflight', '--config', config, '--out', out)
                run, report = read_json(out / 'run.json'), read_json(out / 'preflight.json')
                check = report['segmenters']['lposs']
                row, = [r for r in report['availability'] if r['plan'] == 'S1.5' and r['kind'] == 'stock_lposs']
                self.assertTrue(check['preflight']['ok'])
                self.assertFalse(run['inference_performed'])
                self.assertFalse(check['weights_loaded'])
                self.assertIsNone(check['compatible'])
                self.assertEqual(code, 0 if present else 2)
                self.assertEqual(run['status'], 'completed' if present else 'blocked')
                expected = 'resources_checked' if present else 'unavailable'
                self.assertEqual(check['status'], expected)
                self.assertEqual(row['status'], check['status'])
                if present:
                    self.assertFalse(report['blocked'])
                else:
                    self.assertIn(str(hub), check['reason'])
                    self.assertEqual(row['reason'], check['reason'])
                    self.assertEqual(report['blocked']['lposs'], check['reason'])

    def test_text_inventory_preserves_vocabulary_and_checks_only_local_assets(self):
        from scripts.real_eval.semantic_config import STOCK_REQUIRED_FILES

        root = self.root
        files = (*STOCK_REQUIRED_FILES, 'configs/stock_lposs.yaml', 'sam3/model_builder.py',
                 'sam3/model/sam3_image_processor.py', 'clip.bin', 'sam.pt')
        for path in files:
            (root / path).parent.mkdir(exist_ok=True, parents=True)
            (root / path).write_text('fixture')
        stock = dict(kind='stock_maskclip', source_root=str(root),
                     clip_checkpoint=str(root / 'clip.bin'), variants=['domain'])
        sam = dict(kind='sam3', source_root=str(root), checkpoint=str(root / 'sam.pt'),
                   variants=['domain'])
        config = dict(segmenters=dict(stock=stock, sam=sam), vocabularies=dict(domain=VOCAB))
        result = s1.inventory(config, routes.variants, routes.vocabulary_key)
        self.assertFalse(result['blocked'])
        for check in result['segmenters'].values():
            self.assertEqual(check['status'], 'resources_checked')
            self.assertFalse(check['worker_packages_checked'])
            self.assertEqual(check['vocabularies']['domain']['class_names'], ['CRACK', 'WINDOW'])
        self.assertFalse(result['segmenters']['sam']['bpe_checked'])
        self.assertEqual(result['segmenters']['stock']['score_kind'], 'vocabulary_softmax_uncalibrated')
        stock['softmax_scale'] = 0
        result = s1.inventory(config, routes.variants, routes.vocabulary_key)
        self.assertEqual(list(result['blocked']), ['stock'])

    def test_legacy_maskclip_recipe_cannot_establish_lposs(self):
        root = self.root
        for path in ('models/maskclip/maskclip.py', 'tools/finetune.py',
                     'configs/maskclip.yaml', 'legacy.pth'):
            (root / path).parent.mkdir(exist_ok=True, parents=True)
            (root / path).write_text('fixture')
        spec = dict(kind='finetuned_maskclip', source_root=str(root), checkpoint=str(root / 'legacy.pth'))
        config = dict(segmenters=dict(old=spec))
        result = s1.inventory(config, routes.variants, routes.vocabulary_key)
        self.assertIsNone(result['segmenters']['old']['recipe_bound'])
        recipe = dict(depth=1)
        atomic_json(root / 'config.json', recipe)
        artifacts = {p: sha256(root / p) for p in ('legacy.pth', 'config.json')}
        atomic_json(root / 'run.json', dict(config=recipe, status='completed', artifact_sha256=artifacts))
        spec['training_run'] = str(root)
        result = s1.inventory(config, routes.variants, routes.vocabulary_key)
        self.assertTrue(result['segmenters']['old']['recipe_bound'])
        self.assertEqual(result['segmenters']['old']['class_names'], list(adapters.LEGACY_CLASSES))
        fitted = [row for row in result['availability'] if row['plan'] == 'S1.6']
        self.assertEqual({row['kind'] for row in fitted},
                         {'maskclip_ft', 'lposs_ft', 'maskclip_ft_depth1', 'lposs_ft_depth1'})
        self.assertTrue(all(row['status'] == 'opt_in' and row['segmenter'] is None for row in fitted))


class ComponentStock(adapters._BaseSegmenter):
    """One native LPOSS output with a hole in coverage and competing components."""

    def __init__(self, config, vocabulary):
        self.metadata = dict(class_names=[v['name'] for v in vocabulary])

    def _predict(self, rgb):
        scores = np.full((3, 4, 7), 1 / 3, np.float32)
        for channel, pixels in (
                (1, [(1, 2), (1, 3), (1, 4), (2, 4), (3, 6), (2, 1)]),
                (2, [(0, x) for x in range(1, 6)] + [(1, 5), (2, 5), (2, 0), (3, 1)])):
            for y, x in pixels:
                scores[:, y, x] = .05
                scores[channel, y, x] = .9
        covered = np.ones(rgb.shape[:2], bool)
        covered[2, 1] = False  # high score without LPOSS coverage
        return dict(scores=scores, class_names=self.metadata['class_names'],
                    score_kind='vocabulary_softmax_uncalibrated',
                    extra_arrays=dict(covered=covered))


class BoxProcessor:
    """CPU substitute for the image processor inside the isolated SAM3 worker."""

    def set_image(self, image):
        assert image.size == (7, 4) and image.mode == 'RGB'
        return {'backbone_out': {}}

    def reset_all_prompts(self, state):
        state.pop('prompt', None)

    @staticmethod
    def instances(masks, scores):
        return dict(scores=np.array(scores, np.float32), masks_logits=masks,
                    boxes=np.zeros((len(scores), 4), np.float32))

    def set_text_prompt(self, prompt, state):
        assert 'prompt' not in state
        state['prompt'] = prompt
        return self.instances(np.empty((0, 1, 4, 7)), [])

    def add_geometric_prompt(self, box, label, state):
        assert 'prompt' not in state and label is True
        state['prompt'] = box
        if box == [.5, .5, 3 / 7, .5]:
            masks = np.zeros((2, 1, 4, 7), np.float32)
            masks[:, 0, 1, 3] = 1
            masks[0, 0, 2, 3] = 1
            masks[0, 0, 1, 0] = 1  # outside the box
            masks[0, 0, 1, 2] = .4  # below threshold
            return self.instances(masks, [.8, .9])
        if box == [6.5 / 7, 3.5 / 4, 1 / 7, .25]:
            return self.instances(np.empty((0, 1, 4, 7)), [])
        if box == [.5, 1.5 / 4, 5 / 7, .75]:
            return self.instances(np.ones((1, 1, 4, 7)), [.8])
        if box == [.5 / 7, 2.5 / 4, 1 / 7, .25]:
            return self.instances(np.full((1, 1, 4, 7), .1), [.9])
        raise AssertionError(f'Unexpected geometric prompt {box}')


class ScriptedYOLOE:
    """Replace only the upstream callable inside the detector process."""

    def __init__(self, config):
        self.task = 'segment'
        self.model = SimpleNamespace(args={'text_model': 'mobileclip:blt'})
        self.predictor = SimpleNamespace(imgsz=[640, 640])
        self.mode = Path(config['checkpoint']).read_text()

    def to(self, device):
        assert device == 'cpu'

    def get_text_pe(self, texts):
        assert Path('mobileclip_blt.pt').is_file()
        assert texts == ['other', 'defect', 'crack', 'element']
        return tuple(texts)

    def set_classes(self, names, embeddings):
        self.visual = isinstance(embeddings, np.ndarray)
        if self.visual:
            assert self.predictor is None
            assert names == [f'object{i}' for i in range(len(names))]
            assert embeddings.shape == (1, len(names), 2)
        else:
            assert tuple(names) == embeddings
        self.names = dict(enumerate(names))

    def get_visual_pe(self, image, visual):
        assert self.predictor is None
        assert image.shape == (1, 3, 640, 640) and image.dtype == np.float32
        assert visual.shape == (1, 1, 80, 80) and visual.dtype == np.float32
        assert visual.any() and set(np.unique(visual)) == {0, 1}
        colour = image[0, :2, ::8, ::8][:, visual[0, 0].astype(bool)].mean(axis=1)
        return np.eye(2, dtype=np.float32)[colour.argmax()][None, None]

    def predict(self, image, **options):
        assert image.mode == 'RGB' and image.size == (7, 4)
        assert options == dict(adapters.yoloe.PREDICT, device='cpu')
        self.predictor = SimpleNamespace(imgsz=[640, 640])
        # Simulate letterbox and the documented upstream inverse. The bridge must
        # never divide these native coordinates by the gain a second time.
        data = np.array([
            [6.25, 3.25, 7, 4, .95, 2],
            [4.25, 2, 5.75, 3, .8, 1],  # loses the tie to a later detection
            [2.25, 1.25, 4.75, 2.75, .8, 1],
            [1.1, .1, 5.6, 2.9, .85, 3],
            [0, 2, 1, 3, .2, 0],
        ], np.float32)
        if self.visual:
            if self.mode == 'fail-five' and len(self.names) == 1:
                raise RuntimeError('fixture visual worker failed')
            data = data[2:3].copy()
            data[0, 5] = 0
            if self.mode == 'edge':
                data[0, :4] = [6, 3, 7, 4]
        gain = 640 / 7
        padding = np.array([0, 137, 0, 137])
        padded = data[:, :4] * gain + padding
        data[:, :4] = (padded - padding) / gain
        if self.mode == 'empty':
            data = data[:0]
        elif self.mode == 'unknown':
            data[0, 5] = 42
        elif self.mode == 'malformed':
            data = data[:, :-1]
        result = SimpleNamespace(names=self.names, orig_img=np.asarray(image)[..., ::-1],
                                 orig_shape=(4, 7),
                                 boxes=SimpleNamespace(data=data, orig_shape=(4, 7)),
                                 masks=SimpleNamespace(data=np.zeros((len(data), 640, 640), bool)))
        return [result]


class ScriptedGLA:
    """Only replace the upstream constructor/model in the isolated test process."""

    def __init__(self, config, path, texts, channels):
        words = [line.split('; ') for line in path.read_text().splitlines()]
        assert [w for row in words for w in row] == texts
        self.query_idx = np.array([i for i, row in enumerate(words) for _ in row])
        np.testing.assert_array_equal(self.query_idx, channels)
        self.num_queries, self.num_classes = len(texts), len(words)
        self.mode = Path(config['clip_checkpoint']).read_text()
        self.model_cfg = SimpleNamespace()

    def predict(self, value, samples):
        sample, = samples
        assert sample.metainfo == dict(ori_shape=(4, 7), img_path='frame.png')
        assert value.shape == (1, 3, 336, 588) and value.dtype == np.float32
        self.model_cfg = SimpleNamespace(
            img_h=336, img_w=588, h_grids=2, w_grids=5,
            bbox_list=[(x, x + 224, y, y + 224) for y in (0, 112)
                       for x in (0, 112, 224, 336, 364)])
        if self.mode == 'bad_grid':
            self.model_cfg.bbox_list.pop()
        if self.mode == 'bad_order':
            self.query_idx = self.query_idx[::-1]
        if self.mode == 'labels_only':
            return [SimpleNamespace(pred_sem_seg=SimpleNamespace(data=np.zeros((1, 4, 7))))]
        mean = np.array([122.771, 116.746, 104.094])
        std = np.array([68.501, 66.632, 70.323])
        pixels = value[0, :, 42::84, 42::84]
        np.testing.assert_allclose(pixels[:, 1, 3], ([255, 0, 0] - mean) / std, atol=.03)
        if self.num_classes == 2:
            np.testing.assert_allclose(value[0, :, -1, -1], ([0, 0, 255] - mean) / std,
                                       atol=1e-6)
            probs = np.broadcast_to(np.array([.30, .25, .45])[:, None, None], (3, 4, 7))
        else:
            # Probabilities after the upstream query softmax. The first channel
            # wins an exact tie on the bottom-right pixel, outside label support.
            probs = np.broadcast_to(np.array([.05, .05, .1, .8])[:, None, None], (4, 4, 7)).copy()
            probs[:, pixels[0] > 1] = np.array([.05, .60, .15, .20])[:, None]
            probs[:, -1, -1] = [.4, .1, .1, .4]
        scores = np.stack([probs[self.query_idx == i].max(axis=0)
                           for i in range(self.num_classes)])
        sample.seg_logits = SimpleNamespace(data=scores)
        sample.pred_sem_seg = SimpleNamespace(data=scores.argmax(0)[None])
        return [sample]


def gla_fixture_worker(launch, *, alter_tensor=False):
    script = """
import sys
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
        raise AssertionError('Network forbidden in fixture')
sys.addaudithook(offline)
import numpy as np
from types import SimpleNamespace
from scripts.real_eval import semantic_adapters as adapters, semantic_worker
from tests.test_semantic_adapters import ScriptedGLA

def installation(root, dino, checked):
    checked['sources']['environment'] = dict(fixture=True, executable=sys.executable)

def load(*args):
    return ScriptedGLA(*args), np.asarray, SimpleNamespace

adapters.gla_clip._check_installation = installation
adapters.gla_clip._load = load
"""
    if alter_tensor:
        script += """
prepare = adapters.gla_clip._prepare


def altered(rgb, layout):
    changed = rgb.copy()
    changed[1, 4] = (160, 0, 0)
    return prepare(changed, layout)


adapters.gla_clip._prepare = altered
"""
    script += 'semantic_worker.main()'

    def worker(config):
        exe, root, env, command = launch(config)
        if config['kind'] == 'gla_clip':
            command = [str(exe), '-s', '-B', '-u', '-c', script]
        return exe, root, env, command

    return worker


class YoloeContractTests(unittest.TestCase):
    def test_all_valid_four_by_four_reach_and_refinement(self):
        categories = [dict(id=17, name='ELEMENT'), dict(id=42, name='DEFECT')]
        mapping = [dict(category_id=17, channel=0), dict(category_id=42, channel=1)]
        vocab = [dict(name='DEFECT', prompts=['crack'])]
        data = np.array([[0, 0, 2, 2, .9, 0]], np.float32)
        _, boxes, _, unions = adapters.yoloe.select(
            data, (4, 4), s1._project_head(vocab, categories), vocab, .5, 1)
        self.assertEqual(boxes, [dict(channel=0, name='DEFECT', xyxy=[0, 0, 2, 2])])

        def positive(box, label, state):
            self.assertTrue(label)
            self.assertEqual(box, [.25, .25, .5, .5])
            mask = np.zeros((1, 1, 4, 4), np.float32)
            mask[0, 0, 0, :2] = 1
            return BoxProcessor.instances(mask, [.9])

        processor = BoxProcessor()
        processor.add_geometric_prompt = positive
        native = adapters.sam3_box_queries(processor, {}, vocab, (4, 4),
                                           dict(boxes=boxes, confidence=.5))
        scores, predictions, names = s1.semantic_prediction(native, vocab, 'domain', .5)
        packed = np.ones((4, 4), np.uint16)
        for x, y in ((0, 0), (1, 1), (3, 3)):
            packed[y, x] |= 2
        valid = np.ones((4, 4), bool)
        frame = dict(valid=valid, packed=packed)
        arrays = dict(class_covered=unions['box_union'], covered=unions['box_union'][0],
                      predictions=predictions)
        rows = s1.report.segmentation_metrics(scores, predictions, names, packed, valid,
                                              categories, mapping)
        s1._class_coverage(rows, names, arrays, frame)
        control = s1._box_control(arrays, names, frame,
                                  dict(categories=categories, category_to_channel=mapping), rows)
        self.assertEqual(rows[0]['status'], 'unsupported_class')
        self.assertEqual([control[1][k] for k in ('tp', 'fp', 'fn')], [2, 2, 1])
        defect = rows[1]
        keys = ('valid_pixels', 'gt_positive_pixels_reached', 'fn_inside_boxes', 'fn_outside_boxes')
        self.assertEqual([defect[k] for k in keys], [16, 2, 1, 1])
        self.assertEqual([defect[k] for k in ('tp', 'fp', 'fn', 'f1', 'iou', 'pixel_reach')],
                         [1, 1, 2, .4, .25, 2 / 3])

    def test_rejects_stale_or_untraceable_detections_and_unknown_channels(self):
        detector = adapters.yoloe
        rgb = np.zeros((4, 7, 3), np.uint8)
        meta = dict(revision=detector.REVISION, callable=detector.CALLABLE,
                    predict=detector.PREDICT, transform=detector.transform((4, 7)),
                    rgb_sha256=hash_array(rgb), vocabulary_sha256=digest(VOCAB),
                    prompts=['crack', 'wall crack', 'window'])
        data = np.array([[0, 1, 7, 4, .9, 2]], np.float32)
        for col, value, reason in [(0, -1, 'bounds'), (1, 4, 'bounds'), (2, 8, 'bounds'),
                                   (3, np.inf, 'finite'), (4, np.nan, 'finite'),
                                   (4, 2, 'confidence'), (5, .5, 'class'), (5, 3, 'class')]:
            bad = data.copy()
            bad[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaisesRegex(ValueError, reason):
                detector.validate(dict(detections=bad), meta, rgb, VOCAB)
        for bad in (dict(meta, rgb_sha256=hash_array(rgb + 1)),
                    dict(meta, transform=dict(meta['transform'], boxes='letterbox'))):
            with self.assertRaisesRegex(ValueError, 'Stale'):
                detector.validate(dict(detections=data), bad, rgb, VOCAB)
        with self.assertRaisesRegex(ValueError, 'mask grid'):
            detector.validate(dict(detections=data, detector_masks=np.zeros((1, 4, 7), bool)),
                              meta, rgb, VOCAB)


class FrameComparisonTests(unittest.TestCase):
    """Prepared native frame through the CLI, substituting only inference."""

    def write_split(self, split):
        root = self.root
        row = dict(image_id=2, split=split, building_id='a', view_id='front',
                   width=7, height=4, image_path='frame.png', metadata_status='reviewed',
                   sha256=sha256(root / 'frame.png'))
        atomic_json(root / 'manifest.json', dict(images=[row]))
        atomic_json(root / 'split.json', dict(building_assignments={'a': split}))
        crops = [dict(row, width=4, crop_id=str(x), image_sha256=row['sha256'],
                      x=x, y=0, pad_right=0, pad_bottom=0) for x in (0, 3)]
        (root / 'crops.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in crops))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prepare_frame(Path(tmp.name))

    def prepare_frame(self, root):
        from PIL import Image
        from scripts.real_eval.semantic_config import STOCK_REQUIRED_FILES

        self.root = root
        categories = [dict(id=17, name='ELEMENT'), dict(id=42, name='DEFECT'),
                      dict(id=57, name='OTHER')]
        rgba = np.zeros((4, 7, 4), np.uint8)
        rgba[..., 3] = 255
        rgba[0, 0, 3] = 0
        rgba[1, 3:5, 0] = 255  # TP on tile seam, FP next to it.
        rgba[0, 0, 0] = rgba[3, 5, 0] = rgba[1, 6, 0] = 255  # Ignored.
        self.rgb = rgba[..., :3].copy()
        Image.fromarray(rgba).save(root / 'frame.png')
        valid = np.ones((4, 7), bool)
        valid[3, 5] = False
        np.save(root / 'valid.npy', valid)
        self.write_split('val')
        annotations = [
            dict(id=1, image_id=2, category_id=17, segmentation=[[0, 0, 6, 0, 6, 4, 0, 4]]),
            dict(id=2, image_id=2, category_id=42, segmentation=[[3, 1, 4, 1, 4, 2, 3, 2]]),
            dict(id=3, image_id=2, category_id=42, segmentation=[[1, 2, 2, 2, 2, 3, 1, 3]])]
        self.coco = dict(categories=categories[::-1], images=[dict(id=2, width=7, height=4)],
                         annotations=annotations)
        atomic_json(root / 'coco.json', self.coco)
        dataset = root / 'dataset.json'
        atomic_json(dataset, dict(kind='semantic_crop_index', crop_size=4, stride=3,
                                  source_coco='coco.json', manifest='manifest.json',
                                  split='split.json', crops='crops.jsonl'))
        # Training head and text vocabulary each have their own order.
        training = root / 'training'
        provenance = dict(paths=dict(dataset=str(dataset)), sha256=dict(dataset=sha256(dataset)))
        SingleFrameCommandTests.write_head(training, categories[1::-1],
                                           dataset_provenance=provenance)
        for name in (*STOCK_REQUIRED_FILES, 'configs/stock_lposs.yaml', 'clip.bin', 'dino.pth',
                     'dino/hubconf.py', 'sam3/model_builder.py',
                     'sam3/model/sam3_image_processor.py', 'sam.pt', 'bpe.gz'):
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b'fixture only')
        methods = dict(
            dino_semantic=dict(kind='dino_semantic', training_run=str(training), device='cpu'),
            lposs_stock=dict(kind='stock_lposs', source_root=str(root), device='cpu',
                             clip_checkpoint=str(root / 'clip.bin'),
                             dino_source_root=str(root / 'dino'),
                             dino_checkpoint=str(root / 'dino.pth'), confidence=0),
            sam3=dict(kind='sam3', source_root=str(root), checkpoint=str(root / 'sam.pt'),
                      bpe_path=str(root / 'bpe.gz'), device='cpu', confidence=0))
        vocabulary = [dict(name=c['name'], prompts=[c['name'].lower()]) for c in categories[::-1]]
        self.config = dict(segmenters=methods, vocabularies=dict(domain=vocabulary),
                           change_methods=dict(semantic_dino={}), prepared='never-open')
        self.calls = []

    def bind_training_image(self, **identity):
        image = read_json(self.root / 'manifest.json')['images'][0]
        folder = self.root / 'training'
        train = folder / 'manifest.json'
        atomic_json(train, dict(images=[dict(image, image_id=88, split='train', **identity)]))
        record = read_json(folder / 'run.json')
        recipe = record['config']
        recipe['training_image_ids'] = [88]
        recipe['dataset_provenance']['paths']['manifest'] = str(train)
        recipe['dataset_provenance']['sha256']['manifest'] = sha256(train)
        atomic_json(folder / 'config.json', recipe)
        record['artifact_sha256']['config.json'] = sha256(folder / 'config.json')
        atomic_json(folder / 'run.json', record)

    def predict(self, pool, config, vocabulary, rgb):
        kind = config['kind']
        self.calls.append((kind, vocabulary, hash_array(rgb)))
        metadata = dict(provenance=adapters.preflight(config))
        hit = (rgb[..., 0] == 255).astype(np.float32)
        ones = np.ones_like(hit)
        extras = {}
        if kind == 'dino_semantic':
            scorer = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
            training = read_json(self.root / 'training/config.json')
            current = config.get('current_manifest')
            expected = config.get('expected_categories')
            if current and expected is None:
                expected = read_json(current).get('categories')
            scorer._category_mapping(training, expected)
            metadata['checkpoint_origin_audit'] = scorer._training_origin(training, current)
            recipe = model_recipe()
            metadata.update(head_checkpoint=metadata['provenance']['files']['best.pth'],
                            architecture=recipe, backbone_provenance=dict(architecture=recipe))
            metadata.update(categories=training['categories'], crop_size=config['crop_size'],
                            crop_stride=config['crop_stride'],
                            category_to_channel=training['category_to_channel'])
            names = [c['name'] for c in training['categories']]
            scores = np.stack([hit, ones])
            parts = []
            for x in (0, 3):
                tile = scores[:, :, x:x + 4]
                parts.append(((x, 0, x + 4, 4), tile, tile > .5))
            scores, _, extras['covered'] = s1.stitch(parts, hit.shape, channels=2)
        else:
            names = [v['name'] for v in vocabulary]
            if kind == 'stock_lposs':
                scores = np.stack([ones - 1, hit, 1 - hit])
                covered = np.ones(hit.shape, bool)
                covered[1, 3] = False
                scores[:, ~covered] = 0
                extras = dict(raw_scores=scores * 2, covered=covered)
            else:
                # Supported but no detections, even for the positive GT classes.
                scores = np.zeros((3, *hit.shape), np.float32)
                extras = dict(instance_masks=np.empty((0, *hit.shape), bool))
        return dict(class_names=names, scores=scores, score_kind=s1.SCORES[kind],
                    metadata=metadata, extra_arrays=extras, elapsed_seconds=.01)

    def compare(self, name, *, split='val', image_id=2, code=0, predict=None, cap=None,
                yoloe_cap=None, gla=False):
        out = self.root / name
        config = self.root / 'semantic.json'
        atomic_json(config, self.config)
        args = ['s1-compare', '--config', str(config),
                '--dataset', str(self.root / 'dataset.json'),
                '--split', split, '--image-id', str(image_id), '--out', str(out),
                '--valid-mask', str(self.root / 'valid.npy')]
        if cap is not None:
            args.extend(['--refine-lposs', str(cap)])
        if yoloe_cap is not None:
            args.extend(['--refine-yoloe', str(yoloe_cap)])
        if gla:
            args.append('--include-gla-clip')
        with patch.object(routes.SemanticPool, 'predict', autospec=True,
                          side_effect=predict or self.predict), \
                patch.object(routes.SemanticPool, 'release', autospec=True,
                             side_effect=routes.SemanticPool.release) as release, \
                patch.object(routes, 'Runner', side_effect=AssertionError), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            result = routes.main(args)
        self.assertEqual(result, code, errors.getvalue())
        run = read_json(out / 'run.json')
        task = 'S1-002' if cap is None else 'S1-003'
        if yoloe_cap is not None:
            task = 'S1-004'
        self.assertEqual(run['task'], 'S1-005' if gla else task)
        self.assertEqual(run['config_revision'], digest(read_json(out / 'resolved_config.json')))
        for path, checksum in run['artifact_sha256'].items():
            self.assertEqual(sha256(out / path), checksum)
        return run, release.call_count

    @contextmanager
    def scripted_workers(self, capability=True):
        script = """
import os
from scripts.real_eval import semantic_adapters as adapters, semantic_worker as worker
from tests.test_semantic_adapters import BoxProcessor, ComponentStock, ScriptedYOLOE

def init(self, config, vocabulary):
    self.processor = BoxProcessor()
    self.config, self.vocabulary, self.device = config, vocabulary, 'cpu'
    self.metadata = {'pid': os.getpid(), 'class_names': [v['name'] for v in vocabulary]}

adapters._SAM3Segmenter.__init__ = init
adapters._StockSegmenter = ComponentStock
adapters.yoloe._check_installation = lambda root, files: None
adapters.yoloe._load = ScriptedYOLOE
adapters.yoloe._visual_pe = lambda model, device, image, mask: model.get_visual_pe(image, mask)
adapters.yoloe._class_tensor = lambda array, device: array
""" + ('' if capability else 'BoxProcessor.add_geometric_prompt = None\n') + 'worker.main()'
        launch = s1.remote._worker_launch
        predict = routes.SemanticPool.predict

        def fixture_worker(config):
            exe, root, env, command = launch(config)
            if config['kind'] in ('sam3', 'stock_lposs', 'yoloe'):
                command = [str(exe), '-s', '-B', '-u', '-c', script]
            return exe, root, env, command

        def substitute(pool, config, vocabulary, rgb):
            if config['kind'] == 'dino_semantic':
                return self.predict(pool, config, vocabulary, rgb)
            self.calls.append((config['kind'], vocabulary, hash_array(rgb)))
            return predict(pool, config, vocabulary, rgb)

        methods = self.config['segmenters']
        methods['sam3']['confidence'] = .5
        if 'lposs_stock' in methods:
            methods['lposs_stock']['confidence'] = methods['lposs_stock']['confidence'] or .6
        with patch.object(s1.remote, '_worker_launch', gla_fixture_worker(fixture_worker)):
            yield substitute

    def refine(self, name, *, code=0, cap=2, capability=True, yoloe_cap=None, gla=False):
        with self.scripted_workers(capability) as substitute:
            run, _ = self.compare(name, cap=cap, predict=substitute, code=code,
                                  yoloe_cap=yoloe_cap, gla=gla)
        out = self.root / name
        units = [read_json(out / 'units' / (key + '.json')) for key in run['units']]
        return run, {unit['segmenter']: unit for unit in units}

    def prepare_yoloe(self):
        root = self.root / 'detector'
        for item in ('ultralytics/cfg/default.yaml', 'ultralytics/__init__.py',
                     'third_party/ml-mobileclip/mobileclip/configs/mobileclip_b.json',
                     'mobileclip_blt.pt', 'fixture.pt'):
            path = root / item
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text('fixture')
        self.config['fixture'] = dict(mode='procedural CPU substitutes',
                                      source_sha256=sha256(__file__))
        self.config['detectors'] = dict(yoloe=dict(
            source_root=str(root), device='cpu', worker_python=sys.executable,
            checkpoint=str(root / 'fixture.pt'), text_checkpoint=str(root / 'mobileclip_blt.pt'),
            confidence=.5))
        self.config['vocabularies']['domain'][1]['prompts'].append('crack')
        self.coco['categories'].append(dict(id=99, name='UNAVAILABLE'))
        atomic_json(self.root / 'coco.json', self.coco)

    def yoloe_example(self, path):
        root = Path(path).resolve()
        root.mkdir(parents=True, exist_ok=False)
        self.prepare_frame(root)
        self.prepare_yoloe()
        self.refine('compare', yoloe_cap=2)
        print(root / 'compare/run.json')

    def prepare_gla(self):
        self.prepare_yoloe()
        gla = adapters.gla_clip
        root = self.root / 'gla'
        for name in (gla.BPE, 'open_clip/tokenizer.py', 'prompts/imagenet_template.py',
                     'predict.sh', 'gla_clip_segmentor.py', 'clip.pt', 'dino.pth',
                     'dino/hubconf.py', 'dino/vision_transformer.py', 'dino/utils.py'):
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text('fixture')
        self.config['segmenters']['gla_clip'] = dict(
            kind='gla_clip', source_root=str(root), clip_checkpoint=str(root / 'clip.pt'),
            dino_source_root=str(root / 'dino'), dino_checkpoint=str(root / 'dino.pth'),
            dino_sha256=sha256(root / 'dino.pth'), device='cpu', worker_python=sys.executable)

    def gla_clip_example(self, path):
        root = Path(path).resolve()
        root.mkdir(parents=True, exist_ok=False)
        self.prepare_frame(root)
        self.prepare_gla()
        self.refine('compare', yoloe_cap=2, gla=True)
        print(root / 'compare/run.json')

    def assert_gla_controls(self, five, units, folder):
        for name, unit in five.items():
            for key in ('artifact_sha256', 'cache_key', 'metrics'):
                self.assertEqual(unit[key], units[name][key])
        for key in ('proposals.json', 'yoloe_proposals.json'):
            self.assertEqual(sha256(self.root / 'off' / key), sha256(self.root / folder / key))

    def test_gla_six_results_controls_and_relabel(self):
        self.prepare_gla()
        controls, five = self.refine('off', yoloe_cap=2)
        self.assertEqual(controls['records'], 5)
        self.assertNotIn('gla_clip', [k for k, _, _ in self.calls])
        run, units = self.refine('six', yoloe_cap=2, gla=True)
        self.assertEqual((run['status'], run['records'], run['grid']['known_pixels']),
                         ('completed', 6, 22))
        self.assertEqual([k for k, _, _ in self.calls].count('gla_clip'), 1)
        self.assertEqual([k for k, _, _ in self.calls][-4:],
                         ['dino_semantic', 'stock_lposs', 'gla_clip', 'sam3'])
        self.assertTrue(run['comparison_complete'])
        self.assert_gla_controls(five, units, 'six')
        unit = units['gla_clip']
        self.assertEqual([h['category_id'] for h in unit['head']], [57, 42, 17])
        self.assertEqual(unit['head'][1]['queries'],
                         [dict(index=1, text='defect'), dict(index=2, text='crack')])
        self.assertEqual(unit['confidence'], 0)
        self.assertEqual(unit['tie_pixels'], 1)
        layout = unit['spatial_protocol']['geometry']
        self.assertEqual(layout['grid_hw'], [2, 5])
        self.assertEqual(layout['windows_xyxy'][-1], [364, 112, 588, 336])
        self.assertEqual(layout['window_pad_lrtb'], [0, 0, 0, 0])
        self.assertEqual(unit['metrics'][-1]['status'], 'unsupported_class')
        defect = unit['metrics'][1]
        with np.load(unit['cache_artifact']) as archive:
            self.assertEqual(archive['scores'].dtype, np.float32)
            self.assertTrue(archive['covered'].all())
            self.assertTrue((archive['predictions'].sum(axis=0) == 1).all())
            self.assertTrue(archive['predictions'][0, -1, -1])
            np.testing.assert_array_equal(archive['extra__winner'], archive['scores'].argmax(0))
            source = self.root / 'six/cache/objects' / (run['input_cache_key'] + '.npz')
            with np.load(source) as frame:
                coordinates = np.argwhere(archive['predictions'][1] & frame['valid']).tolist()
                self.assertEqual(coordinates, [[1, 3], [1, 4]])
        # The known defect pixels are (x,y)=(3,1) and (1,2).
        self.assertEqual([defect[k] for k in ('tp', 'fp', 'fn', 'f1', 'iou', 'valid_pixels')],
                         [1, 1, 1, .5, 1 / 3, 22])
        self.coco['annotations'].pop()
        atomic_json(self.root / 'coco.json', self.coco)
        changed, repeated = self.refine('relabel-gla', yoloe_cap=2, gla=True)
        self.assertNotEqual(changed['input_cache_key'], run['input_cache_key'])
        self.assertEqual(repeated['gla_clip']['metrics'][1]['fn'], 0)
        for name, actual in units.items():
            self.assertEqual(actual['artifact_sha256'], repeated[name]['artifact_sha256'])
            self.assertEqual(actual['cache_key'], repeated[name]['cache_key'])
        expected = hash_array(adapters.gla_clip._prepare(self.rgb, layout))
        for folder in ('six', 'relabel-gla'):
            marker = read_json(self.root / folder / 'cache/records' / (unit['cache_key'] + '.json'))
            meta = marker['metadata']['method_metadata']
            self.assertEqual(meta['rgb_sha256'], run['rgb_sha256'])
            self.assertEqual(meta['model_input_sha256'], expected)
            self.assertEqual(marker['spec']['model_input_sha256'], expected)

    def assert_gla_input_failure(self, fault):
        self.prepare_gla()
        _, five = self.refine('off', yoloe_cap=2)
        with fault:
            run, units = self.refine('fault', yoloe_cap=2, gla=True, code=1)
        self.assertEqual((run['status'], run['records']), ('incomplete', 5))
        self.assertFalse(run['comparison_complete'])
        self.assertEqual(set(units), set(five))
        self.assertNotIn('gla_clip', units)
        self.assert_gla_controls(five, units, 'fault')

        out = self.root / 'fault'
        reason = run['reason']['gla_clip']
        self.assertIn('GLA-CLIP model_input_sha256 mismatch', reason)
        with (out / 'coverage.csv').open(newline='') as stream:
            row, = [r for r in csv.DictReader(stream) if r['segmenter'] == 'gla_clip']
        self.assertEqual((row['status'], row['reason']), ('failed', reason))
        events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
        gla = [e for e in events if e.get('segmenter') == 'gla_clip']
        self.assertEqual([e['event_type'] for e in gla], ['method_started', 'method_failed'])
        self.assertEqual(gla[-1]['reason'], reason)

        control = self.root / 'off'
        for pattern in ('units/*.json', 'cache/records/*.json', 'cache/objects/*.npz'):
            self.assertEqual({p.name for p in out.glob(pattern)},
                             {p.name for p in control.glob(pattern)})
        summary = read_json(out / 'metrics.json')
        self.assertFalse(summary['comparison_complete'])
        self.assertEqual({r['segmenter'] for r in summary['classes']}, set(five))
        with (out / 'per_unit.csv').open(newline='') as stream:
            self.assertEqual({r['segmenter'] for r in csv.DictReader(stream)}, set(five))
        baseline = read_json(control / 'metrics.json')
        for key in ('paired_differences', 'yoloe_paired_differences',
                    'box_union_localization_controls'):
            self.assertEqual(summary[key], baseline[key])

    def test_gla_rejects_changed_tensor(self):
        altered = partial(gla_fixture_worker, alter_tensor=True)
        self.assert_gla_input_failure(patch(f'{__name__}.gla_fixture_worker', altered))

    def test_gla_rejects_changed_digest(self):
        predict = routes.SemanticPool.predict

        def altered(pool, config, vocabulary, rgb):
            reply = predict(pool, config, vocabulary, rgb)
            if config['kind'] == 'gla_clip':
                changed = rgb.copy()
                changed[1, 4] = (160, 0, 0)
                layout = adapters.gla_clip.geometry(rgb.shape[:2])
                other = hash_array(adapters.gla_clip._prepare(changed, layout))
                self.assertNotEqual(reply['metadata']['model_input_sha256'], other)
                reply['metadata']['model_input_sha256'] = other
            return reply

        self.assert_gla_input_failure(patch.object(routes.SemanticPool, 'predict', altered))

    def test_gla_missing_and_malformed_keep_five(self):
        self.prepare_gla()
        root = self.root / 'gla'
        (root / 'clip.pt').rename(root / 'unavailable')
        blocked, controls = self.refine('missing-gla', yoloe_cap=2, gla=True, code=2)
        self.assertEqual((blocked['status'], blocked['records']), ('incomplete', 5))
        self.assertIn('clip.pt', blocked['reason']['gla_clip'])
        self.assertNotIn('gla_clip', [k for k, _, _ in self.calls])
        (root / 'clip.pt').write_text('labels_only')
        failed, five = self.refine('bad-gla', yoloe_cap=2, gla=True, code=1)
        self.assertEqual((failed['status'], failed['records']), ('incomplete', 5))
        self.assertIn('seg_logits', failed['reason']['gla_clip'])
        self.assertNotIn('gla_clip', five)
        self.assertEqual(set(five), set(controls))
        for name in controls:
            self.assertEqual(controls[name]['artifact_sha256'], five[name]['artifact_sha256'])

    def test_gla_alias_max_landmarks_and_cache_identity(self):
        self.prepare_gla()
        rows = [dict(name='ELEMENT', prompts=['element', 'wall']),
                dict(name='DEFECT', prompts=['crack'])]
        cfg = dict(segmenters={'gla_clip': self.config['segmenters']['gla_clip']},
                   selection=dict(include_gla_clip=True), vocabularies=dict(domain=rows))
        categories = [dict(id=42, name='DEFECT'), dict(id=17, name='ELEMENT')]
        rgb = self.rgb.copy()
        rgb[-1, -1] = [0, 0, 255]
        run = dict(rgb_sha256=hash_array(rgb), source_sha256=dict(fixture=sha256(__file__)))

        def check():
            checks = s1._compare_preflight(cfg, categories, {}, routes.variants,
                                           routes.vocabulary_key)
            self.assertEqual(checks['gla_clip']['status'], 'resources_checked',
                             checks['gla_clip']['reason'])
            return checks['gla_clip']

        launch = gla_fixture_worker(s1.remote._worker_launch)
        with patch.object(s1.remote, '_worker_launch', launch), \
                s1.remote.SemanticPool(log_dir=self.root / 'logs') as pool:
            original = check()
            self.assertEqual([r['category_id'] for r in original['head']], [17, 42])
            self.assertEqual(original['query_channels'], [0, 0, 1])
            arrays, meta = s1._native_prediction(pool, original, rgb, run)
            np.testing.assert_allclose(arrays['scores'][:, -1, -1], [.30, .45])
            self.assertTrue(arrays['predictions'][1].all())
            self.assertFalse(arrays['predictions'][0].any())
            cache = Cache(self.root / 'aliases')
            key = s1._save_native(original, arrays, meta, cache, run)['cache_key']
            rows[0]['prompts'].reverse()
            reordered = check()
            out, details = s1._native_prediction(pool, reordered, rgb, run)
            changed = s1._save_native(reordered, out, details, cache, run)
            self.assertNotEqual(changed['cache_key'], key)
            self.assertNotEqual(details['method_metadata']['vocabulary_sha256'],
                                meta['method_metadata']['vocabulary_sha256'])
            (self.root / 'gla/gla_clip_segmentor.py').write_text('changed source bytes')
            with self.assertRaisesRegex(RuntimeError, 'source changed after preflight'):
                s1._native_prediction(pool, reordered, rgb, run)
            updated = check()
            out, details = s1._native_prediction(pool, updated, rgb, run)
            self.assertNotEqual(s1._save_native(updated, out, details, cache, run)['cache_key'],
                                changed['cache_key'])
            for mode, message in [('bad_grid', 'window grid'), ('bad_order', 'query order')]:
                (self.root / 'gla/clip.pt').write_text(mode)
                with self.assertRaisesRegex(RuntimeError, message):
                    s1._native_prediction(pool, check(), rgb, run)

    def test_gla_offline_preflight_and_prompts(self):
        self.prepare_gla()
        spec = self.config['segmenters']['gla_clip']
        cfg = dict(segmenters=dict(gla_clip=spec), vocabularies=self.config['vocabularies'])
        path = self.root / 'gla.json'
        atomic_json(path, cfg)
        args = ['s1-check', '--preflight', '--config', str(path), '--out', str(self.root / 'check')]
        launch = gla_fixture_worker(s1.remote._worker_launch)
        with patch.object(s1.remote, '_worker_launch', launch), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(routes.main(args), 0)
        result = read_json(self.root / 'check/preflight.json')
        gla = result['segmenters']['gla_clip']
        slot, = [r for r in result['availability'] if r['plan'] == 'S1.12']
        self.assertEqual((slot['status'], slot['confidence']), ('resources_checked', 0))
        self.assertIsNone(gla['compatible'])
        self.assertFalse(gla['weights_loaded'] or result['inference_performed'])
        self.assertIn('worker_python', gla['preflight']['files'])
        self.assertIn('bpe', gla['preflight']['files'])
        self.assertTrue(gla['preflight']['recipe']['launch']['dynamic_gamma'])
        # The normal interpreter must never accept the scripted files as a real installation.
        self.assertFalse(adapters.preflight(spec)['ok'])
        spec['confidence'] = .2
        bad = s1.inventory(cfg, routes.variants, routes.vocabulary_key)
        self.assertIn('no threshold', bad['blocked']['gla_clip'])
        for prompts in (['a; b'], ['a\nb'], ['word', 'Word'], [' trailing']):
            with self.assertRaises(ValueError):
                adapters.gla_clip.queries([dict(name='CLASS', prompts=prompts)])

    def test_gla_weight_override_is_local_and_narrow(self):
        from unittest.mock import Mock

        gla = adapters.gla_clip
        denied = Mock(side_effect=AssertionError('Downloading weights is forbidden'))
        torch = SimpleNamespace(hub=SimpleNamespace(load=denied, load_state_dict_from_url=denied),
                                load=Mock(return_value={'fixture': 1}))
        openai = SimpleNamespace(download_pretrained_from_url=denied)
        hubconf = Mock()
        options = dict(clip_checkpoint='/fixture/clip.pt', dino_checkpoint='/fixture/dino.pth')
        with gla._local_weights(torch, openai, hubconf, options):
            with self.assertRaises(ValueError):
                openai.download_pretrained_from_url('wrong')
            self.assertEqual(openai.download_pretrained_from_url(gla.CLIP_URL), '/fixture/clip.pt')
            with self.assertRaises(ValueError):
                torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
            model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8')
            hubconf.dino_vitb8.assert_called_once_with(pretrained=False)
            torch.load.assert_called_once_with('/fixture/dino.pth', map_location='cpu',
                                               weights_only=True)
            model.load_state_dict.assert_called_once_with({'fixture': 1}, strict=True)
        self.assertIs(openai.download_pretrained_from_url, denied)
        self.assertIs(torch.hub.load, denied)
        denied.assert_not_called()

    def test_gla_padding_and_impossible_grid(self):
        geometry = adapters.gla_clip.geometry
        layout = geometry((1, 10))
        self.assertEqual(layout['resized_hw'], [205, 2048])
        self.assertEqual(layout['window_pad_lrtb'], [0, 0, 9, 10])
        self.assertEqual(layout['windows_xyxy'][-1], [1824, 0, 2048, 205])
        with self.assertRaisesRegex(ValueError, 'token grid'):
            geometry((1, 15))

    def test_two_proposal_sources_and_counterfactual_labels(self):
        self.prepare_yoloe()
        run, units = self.refine('both', yoloe_cap=2)
        self.assertEqual((run['status'], run['records']), ('completed', 5))
        out = self.root / 'both'
        record = read_json(out / 'yoloe_detections.json')
        self.assertEqual(record['transform']['resized_hw'], [366, 640])
        self.assertEqual(record['transform']['pad_ltrb'], [0, 137, 0, 137])
        self.assertEqual([b['discarded'] for b in record['raw_detections']],
                         [None, 'proposal_cap', None, None, 'below_threshold'])
        self.assertEqual([b['class_id'] for b in record['raw_detections']], [42, 42, 42, 17, 57])
        sent = read_json(out / 'yoloe_proposals.json')
        self.assertEqual([b['xyxy'] for b in sent['boxes']],
                         [[6, 3, 7, 4], [2, 1, 5, 3], [1, 0, 6, 3]])
        self.assertEqual(sent['boxes'][0]['normalized_cxcywh'], [6.5 / 7, .875, 1 / 7, .25])
        self.assertNotIn('lposs_sha256', sent)
        self.assertNotIn('yoloe_sha256', read_json(out / 'proposals.json'))
        cache = Cache(out / 'cache')

        def get(key):
            spec = read_json(cache.root / 'records' / (key + '.json'))['spec']
            return cache.get(spec)

        raw, verified = get(record['yoloe_cache_key'])
        self.assertEqual(verified['artifact_sha256'], sent['yoloe_sha256'])
        self.assertEqual(raw['detector_masks'].shape, (5, 640, 640))
        self.assertFalse(raw['detector_masks'].any())
        self.assertTrue(raw['all_detection_union'][0, 2, 0])
        self.assertFalse(raw['box_union'][0].any())
        unit = units[s1.YOLOE_REFINED]
        arrays, marker = get(unit['cache_key'])
        self.assertEqual(marker['spec']['refinement']['yoloe_cache_key'], verified['cache_key'])
        self.assertNotEqual(unit['cache_key'], units[s1.REFINED]['cache_key'])
        np.testing.assert_array_equal(arrays['class_covered'], raw['box_union'])
        self.assertTrue(arrays['predictions'][1:, 1, 3].all())
        pids = {get(units[k]['cache_key'])[1]['metadata']['method_metadata']['pid']
                for k in ('sam3', s1.REFINED, s1.YOLOE_REFINED)}
        self.assertEqual(len(pids), 1)
        element, defect, other, absent = unit['metrics']
        self.assertEqual(absent['status'], 'unsupported_class')
        self.assertIsNone(other['pixel_reach'])
        self.assertEqual((element['tp'], element['fn']), (15, 7))
        self.assertEqual((defect['tp'], defect['fp'], defect['fn'], defect['valid_pixels']),
                         (1, 1, 1, 22))
        self.assertEqual((defect['gt_positive_pixels_reached'], defect['pixel_reach']), (1, .5))
        summary = read_json(out / 'metrics.json')
        control = summary['box_union_localization_controls'][s1.YOLOE_REFINED][1]
        self.assertEqual((control['tp'], control['fp'], control['fn']), (1, 5, 1))
        self.assertTrue(any(r['baseline'] == s1.REFINED
                            for r in summary['yoloe_paired_differences']))

        self.coco['annotations'].pop()
        atomic_json(self.root / 'coco.json', self.coco)
        changed, repeated = self.refine('relabel-both', yoloe_cap=2)
        self.assertNotEqual(changed['input_cache_key'], run['input_cache_key'])
        self.assertEqual(repeated[s1.YOLOE_REFINED]['metrics'][1]['fn'], 0)
        for method, original in units.items():
            self.assertEqual(original['cache_key'], repeated[method]['cache_key'])
            self.assertEqual(original['artifact_sha256'], repeated[method]['artifact_sha256'])
        for filename in ('proposals.json', 'yoloe_proposals.json'):
            self.assertEqual(sha256(out / filename), sha256(self.root / 'relabel-both' / filename))

    @staticmethod
    def _detector_paths(out):
        key = read_json(out / 'yoloe_detections.json')['yoloe_cache_key']
        marker = out / 'cache/records' / (key + '.json')
        return marker, out / 'cache' / read_json(marker)['artifact_path']

    def _assert_yoloe_parent_failure(self, name, change):
        out = self.root / name
        pool = s1.remote.SemanticPool
        predict, refine = pool.predict, pool.refine_boxes

        def during_text(worker, config, vocabulary, rgb):
            if config['kind'] == 'sam3':
                change(*self._detector_paths(out))
            return predict(worker, config, vocabulary, rgb)

        with patch.object(pool, 'predict', during_text), \
                patch.object(pool, 'refine_boxes', autospec=True, side_effect=refine) as send:
            run, units = self.refine(name, cap=2, yoloe_cap=2, code=1)
        send.assert_called_once()
        self.assertIn('lposs_sha256', send.call_args.args[-1])
        self.assertEqual((run['status'], run['comparison_complete'], run['records']),
                         ('incomplete', False, 4))
        self.assertEqual(set(units), {'dino_semantic', 'lposs_stock', 'sam3', s1.REFINED})
        failed = read_json(out / 'yoloe_proposals.json')
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('YOLOE parent', failed['reason'])
        self.assertEqual(run['reason'], {s1.YOLOE_REFINED: failed['reason']})
        original = read_json(out / 'yoloe_detections.json')
        for key in ('yoloe_cache_key', 'yoloe_sha256', 'proposals_sha256'):
            self.assertEqual(failed[key], original[key])
        summary = read_json(out / 'metrics.json')
        self.assertFalse(summary['comparison_complete'])
        self.assertEqual({r['segmenter'] for r in summary['classes']}, set(units))
        self.assertEqual(set(summary['box_union_localization_controls']), {s1.REFINED})
        self.assertEqual(summary['yoloe_paired_differences'], [])
        self.assertTrue(summary['paired_differences'])

    def test_yoloe_rejects_replaced_parent(self):
        self.prepare_yoloe()
        self.refine('one', cap=2, yoloe_cap=1)
        source_marker, source = self._detector_paths(self.root / 'one')

        def swap(marker, archive):
            self.assertNotEqual(sha256(source), sha256(archive))
            archive.write_bytes(source.read_bytes())

        def swap_and_rehash(marker, archive):
            # Even a self-consistent replacement must differ from the original write.
            swap(marker, archive)
            original, replacement = read_json(marker), read_json(source_marker)
            original.update(artifact_sha256=sha256(archive), arrays=replacement['arrays'])
            atomic_json(marker, original)

        self._assert_yoloe_parent_failure('two', swap)
        self._assert_yoloe_parent_failure('rehashed', swap_and_rehash)

    def test_yoloe_rejects_missing_parent(self):
        self.prepare_yoloe()

        def remove_parent(marker, archive):
            archive.unlink()
            marker.unlink()

        self._assert_yoloe_parent_failure('missing-parent', remove_parent)

    def test_yoloe_only_empty_keeps_every_miss(self):
        self.prepare_yoloe()
        (self.root / 'detector/fixture.pt').write_text('empty')
        run, units = self.refine('no-detections', cap=None, yoloe_cap=1)
        self.assertEqual(run['status'], 'completed')
        self.assertNotIn(s1.REFINED, units)
        unit = units[s1.YOLOE_REFINED]
        self.assertEqual((unit['covered_pixels'], unit['selected_proposals']), (0, 0))
        self.assertEqual([row['fn'] for row in unit['metrics']], [22, 2, 0, None])
        self.assertEqual(unit['metrics'][1]['pixel_reach'], 0)
        self.assertIsNone(unit['metrics'][2]['pixel_reach'])

    def test_yoloe_inventory_and_changed_text_resource(self):
        self.prepare_yoloe()
        cfg = dict(self.config['detectors']['yoloe'], kind='yoloe')
        cfg.pop('confidence')
        vocabulary = self.config['vocabularies']['domain']
        with patch.object(adapters.yoloe, '_check_installation'), \
                patch.object(s1.remote, 'preflight_remote', side_effect=adapters.preflight), \
                patch.object(adapters.yoloe, '_load') as load:
            report = s1.inventory(self.config, routes.variants, routes.vocabulary_key)
            detector = report['detectors']['yoloe']
            slot, = [r for r in report['availability'] if r['plan'] == 'S1.9']
            self.assertEqual((slot['status'], slot['confidence']), ('resources_checked', .5))
            self.assertEqual(detector['prompt_channels'], [0, 1, 1, 2])
            self.assertIsNone(detector['compatible'])
            bound = adapters.asset_fingerprint(detector['preflight'])
            (self.root / 'detector/mobileclip_blt.pt').write_bytes(b'changed text checkpoint')
            with self.assertRaisesRegex(ValueError, 'changed after preflight'):
                adapters.make_segmenter(dict(cfg, s1_assets_sha256=bound), vocabulary)
            load.assert_not_called()
        cfg = self.config['detectors']['yoloe']
        cfg.pop('confidence')
        self.assertIn('confidence', s1._yoloe_check(self.config)['reason'])
        cfg.update(confidence=.5, boxes=[])
        self.assertIn('Unexpected', s1._yoloe_check(self.config)['reason'])

    def test_yoloe_does_not_depend_on_lposs_or_dino(self):
        self.prepare_yoloe()
        del self.config['segmenters']['lposs_stock']
        self.config['segmenters']['dino_semantic']['confidence'] = .25
        run, units = self.refine('independent', yoloe_cap=2, code=2)
        self.assertEqual(set(units), {'sam3', s1.YOLOE_REFINED})
        self.assertEqual(units[s1.YOLOE_REFINED]['selected_proposals'], 3)
        self.assertIn('0.5', run['reason']['dino_semantic'])
        self.assertIn(s1.REFINED, run['reason'])

    def test_yoloe_missing_resources_only_block_requested_detector(self):
        self.prepare_yoloe()
        self.config['detectors']['yoloe']['text_checkpoint'] = str(self.root / 'missing.pt')
        run, units = self.refine('missing-yoloe', yoloe_cap=2, code=2)
        self.assertEqual(run['records'], 4)
        self.assertIn('missing.pt', run['reason'][s1.YOLOE_REFINED])
        self.assertIn(s1.REFINED, units)
        self.assertNotIn(s1.YOLOE_REFINED, units)
        plain, controls = self.refine('off', cap=None)
        self.assertEqual((plain['task'], plain['records']), ('S1-002', 3))
        for name, unit in controls.items():
            self.assertEqual(unit['artifact_sha256'], units[name]['artifact_sha256'])
        with patch.object(s1.remote, 'preflight_remote') as resolve:
            for cap in (0, 17):
                with self.assertRaises(SystemExit):
                    self.compare(f'bad-yoloe-{cap}', yoloe_cap=cap)
            resolve.assert_not_called()

    def test_bad_yoloe_outputs_fail_only_refinement(self):
        self.prepare_yoloe()
        for mode, reason in [('unknown', 'Unknown YOLOE output class'),
                             ('malformed', 'finite N x 6')]:
            with self.subTest(mode=mode):
                (self.root / 'detector/fixture.pt').write_text(mode)
                run, units = self.refine(mode, yoloe_cap=2, code=1)
                self.assertEqual((run['records'], run['status']), (4, 'incomplete'))
                self.assertIn(reason, run['reason'][s1.YOLOE_REFINED])
                self.assertNotIn(s1.YOLOE_REFINED, units)
                self.assertIn(s1.REFINED, units)
                self.assertFalse((self.root / mode / 'yoloe_detections.json').exists())

    def test_lposs_to_sam3_native_boxes_and_counterfactual_labels(self):
        run, units = self.refine('boxes')
        out = self.root / 'boxes'
        self.assertEqual((run['status'], run['records']), ('completed', 4))
        self.assertEqual([c[0] for c in self.calls], ['dino_semantic', 'stock_lposs', 'sam3'])
        self.assertEqual((run['grid']['known_pixels'], run['grid']['unknown_label_pixels'],
                          run['grid']['invalid_known_pixels']), (22, 4, 2))
        report = read_json(out / 'metrics.json')
        self.assertEqual(report['common_class_ids'], [17, 42])
        prompts = read_json(out / 'proposals.json')
        self.assertEqual(prompts['lposs_sha256'], units['lposs_stock']['artifact_sha256'])
        self.assertEqual(prompts['rgb_sha256'], hash_array(self.rgb))
        self.assertEqual([(c['class_id'], c['candidates'], c['selected'], c['accepted_masks'],
                           c['discarded']['proposal_cap']) for c in prompts['classes']],
                         [(57, 0, 0, 0, 0), (42, 2, 2, 2, 0), (17, 3, 2, 1, 1)])
        self.assertEqual([(p['class_id'], p['xyxy'], p['rejection']) for p in prompts['boxes']],
                         [(42, [2, 1, 5, 3], None), (42, [6, 3, 7, 4], 'no_instances'),
                          (17, [1, 0, 6, 3], None), (17, [0, 2, 1, 3], 'no_positive_mask_in_box')])
        refined = units[s1.REFINED]
        self.assertEqual((refined['covered_pixels'], refined['uncovered_known_pixels']), (17, 6))
        self.assertEqual(refined['lposs_elapsed_seconds'], units['lposs_stock']['elapsed_seconds'])
        self.assertGreaterEqual(refined['elapsed_seconds'], 0)
        cache = Cache(out / 'cache')

        def native(unit):
            marker = read_json(cache.root / 'records' / (unit['cache_key'] + '.json'))
            arrays, verified = cache.get(marker['spec'])
            self.assertEqual(verified['artifact_sha256'], unit['artifact_sha256'])
            return arrays, verified['metadata']['method_metadata']

        arrays, geometric = native(refined)
        standalone, text = native(units['sam3'])
        self.assertEqual(text['pid'], geometric['pid'])
        self.assertFalse(standalone['predictions'].any())
        self.assertFalse(geometric['text_used'])
        self.assertEqual(geometric['prompt_texts'], [])
        self.assertEqual(geometric['normalized_cxcywh'][1], [6.5 / 7, .875, 1 / 7, .25])
        expected = np.zeros((3, 4, 7), bool)
        expected[1, 1:3, 3] = True
        expected[2, :3, 1:6] = True
        np.testing.assert_array_equal(arrays['predictions'], expected)
        # Two 2x3 DEFECT masks, one 3x5 ELEMENT mask, each byte-aligned.
        np.testing.assert_array_equal(arrays['extra__accepted_masks'], [72, 64, 255, 254])
        self.assertEqual([p['mask_bytes'] for p in prompts['boxes']],
                         [[0, 2], [2, 2], [2, 4], [4, 4]])
        entry = read_json(cache.root / 'records' / (refined['cache_key'] + '.json'))
        damaged = arrays['extra__accepted_masks'].copy()
        damaged[0] = 64  # Remove a positive pixel while preserving the byte count.
        with self.assertRaisesRegex(ValueError, 'disagree with predictions'):
            s1._prompt_results(entry['spec']['refinement'],
                               dict(arrays, extra__accepted_masks=damaged), entry['metadata'])
        self.assertAlmostEqual(arrays['scores'][1, 1, 3], .9)
        self.assertTrue(arrays['predictions'][2, 2, 1])  # valid black pixel
        self.assertTrue(arrays['class_covered'][1, 3, 6])  # unknown label
        element, defect, other = refined['metrics']
        keys = ('tp', 'fp', 'fn', 'fn_outside_boxes', 'fn_inside_boxes', 'valid_pixels')
        self.assertEqual([element[k] for k in keys], [15, 0, 7, 6, 1, 22])
        self.assertEqual([defect[k] for k in keys], [1, 1, 1, 1, 0, 22])
        self.assertEqual((defect['f1'], defect['iou'], other['f1']), (.5, 1 / 3, None))
        pair, = [r for r in report['paired_differences']
                 if r['baseline'] == 'lposs_stock' and r['class_id'] == 42]
        self.assertEqual((pair['delta_tp'], pair['delta_fp'], pair['delta_fn']), (0, -2, 0))
        self.assertAlmostEqual(pair['delta_f1'], 1 / 6)
        self.assertAlmostEqual(pair['delta_iou'], 2 / 15)
        self.assertAlmostEqual(pair['delta_coverage_fraction'], -15 / 22)

        self.coco['annotations'].pop()
        self.coco['annotations'][0]['segmentation'] = [[0, 0, 7, 0, 7, 4, 0, 4]]
        atomic_json(self.root / 'coco.json', self.coco)
        changed, repeated = self.refine('relabel')
        self.assertNotEqual(changed['input_cache_key'], run['input_cache_key'])
        self.assertEqual(changed['grid']['known_pixels'], 26)
        self.assertEqual(repeated[s1.REFINED]['metrics'][1]['fn'], 0)
        self.assertEqual(read_json(self.root / 'relabel/proposals.json'), prompts)
        for method, unit in units.items():
            self.assertEqual(repeated[method]['cache_key'], unit['cache_key'])
            self.assertEqual(repeated[method]['artifact_sha256'], unit['artifact_sha256'])

    def test_refinement_no_proposals_keeps_all_misses(self):
        self.config['segmenters']['lposs_stock']['confidence'] = .99
        run, units = self.refine('empty')
        self.assertEqual((run['status'], run['records']), ('completed', 4))
        unit = units[s1.REFINED]
        self.assertEqual((unit['selected_proposals'], unit['covered_pixels']), (0, 0))
        self.assertEqual((unit['metrics'][0]['fn'], unit['metrics'][1]['fn']), (22, 2))
        self.assertEqual(read_json(self.root / 'empty/proposals.json')['boxes'], [])

    def test_refinement_needs_no_dino_and_preserves_standalone_hashes(self):
        self.config['segmenters']['dino_semantic']['confidence'] = .25
        _, controls = self.refine('plain', cap=None, code=2)
        self.assertFalse((self.root / 'plain/proposals.json').exists())
        run, units = self.refine('no-dino', code=2)
        self.assertEqual((run['status'], run['records']), ('incomplete', 3))
        self.assertIn('0.5', run['reason']['dino_semantic'])
        self.assertEqual(units[s1.REFINED]['accepted_masks'], 3)
        for method in ('lposs_stock', 'sam3'):
            self.assertEqual(units[method]['artifact_sha256'], controls[method]['artifact_sha256'])
            self.assertEqual(units[method]['cache_key'], controls[method]['cache_key'])

    def test_missing_lposs_cannot_become_an_empty_proposal_success(self):
        del self.config['segmenters']['lposs_stock']
        with patch.object(routes.SemanticPool, 'refine_boxes') as refine:
            run, _ = self.compare('no-stock', cap=2, code=2)
        self.assertIn('LPOSS', run['reason'][s1.REFINED])
        self.assertEqual(run['records'], 2)
        refine.assert_not_called()

    def test_invalid_box_response_is_not_published(self):
        def stale(pool, config, vocabulary, rgb, batch):
            native = self.predict(pool, config, vocabulary, rgb)
            native['metadata'].update(proposals_sha256='0' * 64, text_used=False,
                                      prompt_texts=[], positive_boxes=True)
            return native

        with patch.object(routes.SemanticPool, 'refine_boxes', autospec=True, side_effect=stale):
            run, _ = self.compare('bad-response', cap=2, code=1)
        self.assertIn('does not match', run['reason'][s1.REFINED])
        self.assertEqual((run['records'], run['status']), (3, 'incomplete'))
        self.assertEqual(read_json(self.root / 'bad-response/proposals.json')['status'], 'failed')

    def test_missing_geometric_method_preserves_standalones(self):
        run, units = self.refine('unsupported', code=2, capability=False)
        self.assertEqual(set(units), {'dino_semantic', 'lposs_stock', 'sam3'})
        self.assertIn('add_geometric_prompt', run['reason'][s1.REFINED])
        self.assertEqual(read_json(self.root / 'unsupported/proposals.json')['status'], 'blocked')

    def test_invalid_refinement_cap_fails_before_inference(self):
        for cap in (0, -1, 17):
            with self.subTest(cap=cap):
                with self.assertRaises(SystemExit) as exc:
                    self.compare(f'cap-{cap}', cap=cap)
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse((self.root / f'cap-{cap}').exists())
        self.assertFalse(self.calls)

    def assert_dino_blocked(self, name, reason):
        run, calls = self.compare(name, code=2)
        self.assertEqual((run['status'], run['records'], calls), ('incomplete', 2, 2))
        self.assertFalse(run['comparison_complete'])
        self.assertIn(reason, run['reason']['dino_semantic'])
        self.assertEqual([c[0] for c in self.calls], ['stock_lposs', 'sam3'])

    @staticmethod
    def checkpoint_audit(out, unit):
        record = read_json(out / 'cache/records' / (unit['cache_key'] + '.json'))
        return record['metadata']['method_metadata']['checkpoint_origin_audit']

    def test_adapted_dino_identity_and_stale_worker(self):
        from facade_change.segmentation import HEAD_DESCRIPTIONS

        folder = self.root / 'training'
        record = read_json(folder / 'run.json')
        keys = set()

        def predict(pool, config, vocabulary, rgb):
            result = self.predict(pool, config, vocabulary, rgb)
            if config['kind'] == s1.DINO:
                result['metadata']['architecture'] = recipe
                result['metadata']['backbone_provenance']['architecture'] = recipe
            return result

        for plan, head, rank in [('S1.0', 'linear', 0), ('S1.2', 'cnn', 0), ('S1.3', 'linear', 8)]:
            recipe = model_recipe(head, rank)
            record['model'].update(architecture=recipe, head=HEAD_DESCRIPTIONS[head])
            record['config']['architecture'] = recipe
            atomic_json(folder / 'config.json', record['config'])
            record['artifact_sha256']['config.json'] = sha256(folder / 'config.json')
            atomic_json(folder / 'run.json', record)
            run, _ = self.compare(plan, predict=predict)
            unit = read_json(self.root / plan / 'units' / (run['units'][0] + '.json'))
            self.assertEqual((unit['plan'], unit['confidence']), (plan, .5))
            keys.add(unit['cache_key'])
        self.assertEqual(len(keys), 3)
        # The legacy worker supplies no evidence of the requested LoRA adapters.
        bad, _ = self.compare('stale', code=1)
        self.assertEqual((bad['status'], bad['records']), ('incomplete', 2))
        self.assertIn('architecture', bad['reason'][s1.DINO])

    def test_legacy_worker_must_match_checkpoint_and_loaded_architecture(self):
        def predict(pool, config, vocabulary, rgb):
            result = self.predict(pool, config, vocabulary, rgb)
            if config['kind'] == s1.DINO:
                result['metadata'][field] = value
            return result

        lora = model_recipe(lora_rank=8)
        for field, value in [('architecture', lora),
                             ('backbone_provenance', dict(architecture=lora)),
                             ('head_checkpoint', dict(sha256='0' * 64)), ('head_checkpoint', {})]:
            with self.subTest(field=field, value=value):
                name = f'conflict-{len(self.calls)}'
                run, _ = self.compare(name, predict=predict, code=1)
                self.assertEqual((run['status'], run['records']), ('incomplete', 2))
                self.assertIn('best.pth' if field == 'head_checkpoint' else 'architecture',
                              run['reason'][s1.DINO])

    def test_checkpoint_audit_uses_selected_manifest(self):
        self.bind_training_image()
        selected = self.root / 'manifest.json'
        duplicate = self.root / 'copy.json'
        duplicate.write_bytes(selected.read_bytes())
        dino = self.config['segmenters']['dino_semantic']
        for name, path in [('omitted', None), ('matching', selected), ('copy', duplicate)]:
            with self.subTest(name=name):
                if path:
                    dino['current_manifest'] = str(path)
                run, _ = self.compare(name)
                out = self.root / name
                check = read_json(out / 'preflight.json')['segmenters']['dino_semantic']
                worker = check['preflight']
                self.assertEqual(worker['config'].get('current_manifest'), str(selected))
                unit = read_json(out / 'units' / (run['units'][0] + '.json'))
                audit = self.checkpoint_audit(out, unit)
                self.assertEqual(audit['current_manifest'], worker['files']['current_manifest'])
                self.assertEqual(audit['current_manifest']['sha256'],
                                 run['dataset_provenance']['sha256']['manifest'])
                self.assertTrue(audit['known_checkpoint_train_holdout_overlap'])
                self.assertFalse(audit['checkpoint_train_holdout_identity_disjointness_verified'])
                match = dict(image_id=2, building_id='a',
                             matched_on=['building_id', 'view_id', 'sha256'])
                self.assertEqual(audit['train_overlap_by_current_split']['val'], [match])
                self.assertTrue(audit['warnings'])

    def test_disjoint_training_with_subset_head(self):
        self.bind_training_image(building_id='b', view_id='other', sha256='c' * 64)
        manifest = self.root / 'manifest.json'
        atomic_json(manifest, dict(read_json(manifest), categories=self.coco['categories']))
        run, _ = self.compare('disjoint')
        unit = read_json(self.root / 'disjoint/units' / (run['units'][0] + '.json'))
        audit = self.checkpoint_audit(self.root / 'disjoint', unit)
        self.assertTrue(audit['checkpoint_train_holdout_identity_disjointness_verified'])
        self.assertFalse(audit['known_checkpoint_train_holdout_overlap'])
        self.assertEqual(unit['metrics'][2]['status'], 'unsupported_class')

    def test_train_match_is_a_valid_diagnostic(self):
        self.write_split('train')
        self.bind_training_image()
        run, _ = self.compare('train', split='train')
        unit = read_json(self.root / 'train/units' / (run['units'][0] + '.json'))
        audit = self.checkpoint_audit(self.root / 'train', unit)
        matches = audit['train_overlap_by_current_split']['train']
        self.assertEqual([row['image_id'] for row in matches], [2])
        self.assertFalse(audit['known_checkpoint_train_holdout_overlap'])

    def test_stale_current_manifest_blocks_only_dino(self):
        self.bind_training_image()
        stale = self.root / 'stale.json'
        atomic_json(stale, dict(images=[dict(image_id=99, split='val', building_id='b',
                                             view_id='other', sha256='c' * 64)]))
        self.config['segmenters']['dino_semantic']['current_manifest'] = str(stale)
        self.assert_dino_blocked('stale', 'current_manifest')

    def test_manifest_change_after_selection_blocks_only_dino(self):
        self.bind_training_image()
        preflight = s1.remote.preflight_remote

        def replace_manifest(options):
            if options['kind'] == 'dino_semantic':
                atomic_json(self.root / 'manifest.json', dict(images=[dict(image_id=99)]))
            return preflight(options)

        with patch.object(s1.remote, 'preflight_remote', replace_manifest):
            self.assert_dino_blocked('changed', 'current_manifest')

    def test_mismatched_worker_audit_is_not_published(self):
        self.bind_training_image()

        def changed_during_activation(pool, config, vocabulary, rgb):
            result = self.predict(pool, config, vocabulary, rgb)
            if config['kind'] == 'dino_semantic':
                # The worker hashed the right file, then the scorer saw different bytes.
                current = self.root / 'manifest.json'
                changed = dict(image_id=99, split='val', building_id='b')
                atomic_json(current, dict(images=[changed]))
                scorer = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
                training = read_json(self.root / 'training/config.json')
                result['metadata']['checkpoint_origin_audit'] = scorer._training_origin(
                    training, current)
            return result

        run, _ = self.compare('drift', code=1, predict=changed_during_activation)
        self.assertEqual((run['status'], run['records']), ('incomplete', 2))
        self.assertIn('current_manifest', run['reason']['dino_semantic'])

    def test_frozen_confidence_and_generic_inventory(self):
        def constant(pool, config, vocabulary, rgb):
            result = self.predict(pool, config, vocabulary, rgb)
            if config['kind'] == 'dino_semantic':
                result['scores'][0].fill(.30)
            return result

        for name in ('lposs_stock', 'sam3'):
            self.config['segmenters'][name]['variants'] = ['domain']
        for name, value in [('omitted', .25), ('explicit', .5)]:
            if name == 'explicit':
                self.config['segmenters']['dino_semantic']['confidence'] = .5
            inventory = s1.inventory(self.config, routes.variants, routes.vocabulary_key)
            self.assertFalse(inventory['blocked'])
            self.assertEqual(inventory['segmenters']['dino_semantic']['confidence'], value)
            run, _ = self.compare(name, predict=constant)
            unit = read_json(self.root / name / 'units' / (run['units'][0] + '.json'))
            self.assertEqual(unit['confidence'], .5)
            self.assertEqual([unit['metrics'][1][k] for k in ('tp', 'fp', 'fn')], [0, 0, 2])

    def test_conflicting_confidence_blocks_only_dino(self):
        self.config['segmenters']['dino_semantic']['confidence'] = .25
        self.assert_dino_blocked('override', 'confidence=0.5')

    def test_native_comparison_and_counterfactual_labels(self):
        run, released = self.compare('first')
        self.assertEqual((run['status'], run['records'], released), ('completed', 3, 3))
        self.assertEqual([x[0] for x in self.calls], ['dino_semantic', 'stock_lposs', 'sam3'])
        self.assertFalse(self.calls[0][1])
        self.assertEqual(self.calls[1][1], self.calls[2][1])
        self.assertEqual({x[2] for x in self.calls}, {hash_array(self.rgb)})
        first = self.root / 'first'
        report = read_json(first / 'metrics.json')
        self.assertEqual(report['common_class_ids'], [17, 42])
        self.assertEqual(run['grid']['shape'], [4, 7])
        self.assertEqual(run['grid']['known_pixels'], 22)
        self.assertEqual(report['methods'][1]['uncovered_known_pixels'], 1)
        cache = Cache(first / 'cache')

        def arrays(key):
            entry = read_json(cache.root / 'records' / (key + '.json'))
            return cache.get(entry['spec'])[0]

        source = arrays(run['input_cache_key'])
        np.testing.assert_array_equal(source['rgb'], self.rgb)
        self.assertTrue(source['valid'][2, 1])  # black defect
        self.assertFalse(source['valid'][:, 6].any())  # unknown
        units = [read_json(first / 'units' / (key + '.json')) for key in run['units']]
        audit = self.checkpoint_audit(first, units[0])
        self.assertFalse(audit['training_manifest_verified'])
        self.assertFalse(audit['checkpoint_train_holdout_identity_disjointness_verified'])
        self.assertTrue(audit['warnings'])
        dino, stock, sam = [arrays(u['cache_key']) for u in units]
        self.assertEqual(dino['predictions'].shape, (2, 4, 7))
        self.assertTrue(dino['predictions'][:, 1, 3].all())
        self.assertFalse(stock['predictions'][:, 1, 3].any())
        self.assertIn('extra__raw_scores', stock)
        self.assertFalse(sam['predictions'].any())
        self.assertEqual([h['category_id'] for h in units[1]['head']], [57, 42, 17])
        element, defect, missing = units[0]['metrics']
        self.assertEqual(element['tp'], 22)
        self.assertEqual([defect[k] for k in ('tp', 'fp', 'fn', 'f1', 'iou')],
                         [1, 1, 1, .5, 1 / 3])
        self.assertEqual((missing['status'], missing['f1']), ('unsupported_class', None))
        for unit in units[1:]:
            defect = unit['metrics'][1]
            self.assertEqual((defect['fn'], defect['valid_pixels']), (2, 22))

        self.coco['annotations'].pop()
        atomic_json(self.root / 'coco.json', self.coco)
        other, _ = self.compare('second')
        self.assertEqual(self.calls[:3], self.calls[3:])
        self.assertNotEqual(run['input_cache_key'], other['input_cache_key'])
        for unit, key in zip(units, other['units']):
            changed = read_json(self.root / 'second/units' / (key + '.json'))
            self.assertEqual(unit['cache_key'], changed['cache_key'])
            self.assertEqual(unit['artifact_sha256'], changed['artifact_sha256'])
            self.assertEqual(changed['metrics'][1]['fn'], unit['metrics'][1]['fn'] - 1)

    def test_selection_before_rgb_or_worker(self):
        with patch.object(PreparedData, 'load_image') as load, \
                patch.object(s1.remote, 'preflight_remote') as preflight:
            self.assertRaises(SystemExit, self.compare, 'test', split='test')
            for name, split, image_id in [('wrong', 'train', 2), ('absent', 'val', 5)]:
                run, calls = self.compare(name, split=split, image_id=image_id, code=1)
                self.assertEqual((run['status'], calls), ('failed', 0))
            load.assert_not_called()
            preflight.assert_not_called()

    def test_train_without_extra_mask_through_isolated_worker(self):
        # Exercise the actual init, asset binding, RGB archive and close protocol.
        # Only the constructor in the test child is replaced. No weight loader runs.
        script = """
import numpy as np
from scripts.real_eval import semantic_adapters as adapters, semantic_worker as worker

class EmptyQueries:
    def __init__(self, config, vocabulary):
        self.names = [row['name'] for row in vocabulary]
        self.metadata = dict(class_names=self.names)

    def predict(self, rgb):
        return dict(class_names=self.names, score_kind='max_instance_score_times_mask_probability',
                    scores=np.zeros((len(self.names), *rgb.shape[:2]), np.float32))

    def close(self):
        pass

adapters._SAM3Segmenter = EmptyQueries
worker.main()
"""
        launch = s1.remote._worker_launch

        def fixture_worker(config):
            exe, root, env, _ = launch(config)
            return exe, root, env, [str(exe), '-s', '-B', '-u', '-c', script]

        self.write_split('train')
        self.config['segmenters'] = {'sam3': self.config['segmenters']['sam3']}
        config, out = self.root / 'semantic.json', self.root / 'train'
        atomic_json(config, self.config)
        args = ['s1-compare', '--config', str(config),
                '--dataset', str(self.root / 'dataset.json'),
                '--split', 'train', '--image-id', '2', '--out', str(out)]
        with patch.object(s1.remote, '_worker_launch', fixture_worker), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(routes.main(args), 2)
            run = read_json(out / 'run.json')
            self.assertEqual(routes.main(args), 2)
        self.assertEqual(read_json(out / 'run.json'), run)
        self.assertEqual((run['status'], run['records']), ('incomplete', 1), run['reason'])
        self.assertEqual(run['grid']['known_pixels'], 23)
        unit = read_json(out / 'units' / (run['units'][0] + '.json'))
        self.assertEqual((unit['segmenter'], unit['metrics'][1]['fn']), ('sam3', 2))
        self.assertGreaterEqual(unit['init_seconds'], 0)

    def test_blocked_and_failed_methods_leave_other_results_intact(self):
        self.config['segmenters']['dino_semantic']['training_run'] = str(self.root / 'missing')
        self.config['segmenters']['lposs_stock']['clip_checkpoint'] = str(self.root / 'absent.bin')
        run, calls = self.compare('partial', code=2)
        self.assertEqual((run['status'], calls, run['records']), ('incomplete', 1, 1))
        self.assertEqual(self.calls[0][0], 'sam3')
        self.assertIn('training_run', run['reason']['dino_semantic'])
        self.assertIn('absent.bin', run['reason']['lposs_stock'])

    def test_bad_geometry_and_load_failure_do_not_prevent_sam(self):
        self.config['segmenters']['dino_semantic']['crop_stride'] = 1

        def broken_stock(pool, config, vocabulary, rgb):
            if config['kind'] == 'stock_lposs':
                raise RuntimeError('incompatible weights')
            return self.predict(pool, config, vocabulary, rgb)

        run, calls = self.compare('load-error', code=1, predict=broken_stock)
        self.assertEqual((run['status'], run['records'], calls), ('incomplete', 1, 2))
        self.assertIn('crop_stride', run['reason']['dino_semantic'])
        self.assertIn('incompatible weights', run['reason']['lposs_stock'])
        self.assertEqual(self.calls[0][0], 'sam3')

    def test_changed_asset_rejected_before_loading(self):
        spec = self.config['segmenters']['sam3']
        checked = s1.remote.preflight_remote(spec)
        bound = adapters.asset_fingerprint(checked)
        (self.root / 'sam.pt').write_bytes(b'changed')
        with patch.object(adapters, '_SAM3Segmenter') as constructor:
            with self.assertRaisesRegex(ValueError, 'changed after preflight'):
                adapters.make_segmenter(dict(spec, s1_assets_sha256=bound), VOCAB)
            constructor.assert_not_called()

    def test_conflicting_identity_and_unexpected_worker_order(self):
        self.config['vocabularies']['domain'][0]['category_id'] = 17

        def swapped(*args):
            result = self.predict(*args)
            result['class_names'].reverse()
            return result

        run, calls = self.compare('conflict', code=1, predict=swapped)
        self.assertEqual((run['records'], calls), (0, 1))
        self.assertIn('class order', run['reason']['dino_semantic'])
        self.assertIn('Conflicting', run['reason']['sam3'])


class BatchComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prepare_batch(Path(tmp.name))

    def prepare_batch(self, root):
        from PIL import Image

        self.root = root
        self.fixture = FrameComparisonTests()
        self.fixture.prepare_frame(root)
        self.fixture.prepare_gla()
        self.fixture.config['segmenters'][s1.DINO]['confidence'] = .5
        with Image.open(root / 'frame.png') as source:
            pixels = np.array(source)
        pixels[1, 4] = [160, 0, 0, 255]
        Image.fromarray(pixels).save(root / 'second.png')
        first = read_json(root / 'manifest.json')['images'][0]
        second = dict(first, image_id=7, building_id='b', view_id='side', image_path='second.png',
                      sha256=sha256(root / 'second.png'))
        self.images = [first, second]
        self.write_images()
        coco = self.fixture.coco
        coco['images'].append(dict(id=7, width=7, height=4))
        coco['annotations'] += [dict(a, id=a['id'] + 10, image_id=7) for a in coco['annotations']]
        atomic_json(root / 'coco.json', coco)
        self.options = ['--include-gla-clip', '--refine-lposs', '2', '--refine-yoloe', '2']
        self.mask = ['--valid-mask', '2', str(root / 'valid.npy')]

    def write_images(self):
        atomic_json(self.root / 'manifest.json', dict(images=self.images))
        ownership = {r['building_id']: r['split'] for r in self.images if r.get('building_id')}
        atomic_json(self.root / 'split.json', dict(building_assignments=ownership))
        crops = [dict(row, width=4, crop_id=f"{row['image_id']}-{x}", image_sha256=row['sha256'],
                      x=x, y=0, pad_right=0, pad_bottom=0) for row in self.images for x in (0, 3)]
        (self.root / 'crops.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in crops))

    def invoke(self, name, ids=('7', '2'), *, code=0, split='val', mask=None, options=None,
               resume=None, single=False, fault=None):
        out = self.root / name
        config = self.root / 'semantic.json'
        command = 's1-compare' if single else 's1-compare-batch'
        args = [command, '--config', str(config), '--dataset', str(self.root / 'dataset.json'),
                '--split', split, '--out', str(out), '--image-id' if single else '--image-ids',
                *ids, *(self.options if options is None else options),
                *(self.mask if mask is None else mask)]
        if resume:
            args.extend(['--resume-from', str(self.root / resume)])
        with self.fixture.scripted_workers() as predict:
            atomic_json(config, self.fixture.config)

            def substitute(pool, spec, vocabulary, rgb):
                if fault:
                    fault(spec['kind'], rgb)
                return predict(pool, spec, vocabulary, rgb)

            with patch.object(routes.SemanticPool, 'predict', substitute), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
                actual = routes.main(args)
        self.assertEqual(actual, code, errors.getvalue())
        run = read_json(out / 'run.json')
        for rel, checksum in run['artifact_sha256'].items():
            self.assertEqual(sha256(out / rel), checksum)
        if single or not (out / 'batch.json').exists():
            return run
        return read_json(out / 'batch.json')

    @staticmethod
    def units(folder):
        records = [read_json(p) for p in (folder / 'units').glob('*.json')]
        return {r['segmenter']: r for r in records}

    def assert_parity(self, entry, single):
        out = Path(entry['run_path']).parent
        saved = read_json(out / 'run.json')
        for field in ('image', 'rgb_sha256', 'input_cache_key', 'grid', 'ontology_sha256'):
            self.assertEqual(saved[field], single[field])
        original = self.root / single['run_id']
        for path in ('proposals.json', 'yoloe_proposals.json'):
            self.assertEqual(sha256(out / path), sha256(original / path))
        units = self.units(out)
        self.assertEqual(set(units), set(s1.BATCH_METHODS))
        for name, expected in self.units(original).items():
            unit = units[name]
            for field in ('artifact_sha256', 'cache_key', 'metrics', 'head'):
                self.assertEqual(unit[field], expected[field])
            with np.load(unit['cache_artifact']) as got, \
                    np.load(expected['cache_artifact']) as ref:
                np.testing.assert_array_equal(got['predictions'], ref['predictions'])
                np.testing.assert_array_equal(got['covered'], ref['covered'])
            if name == s1.GLA:
                path = 'cache/records/' + unit['cache_key'] + '.json'
                self.assertEqual(read_json(out / path)['spec']['model_input_sha256'],
                                 read_json(original / path)['spec']['model_input_sha256'])

    def assert_dino_diagnostics(self, result, expected):
        self.assertTrue(result['comparison_complete'])
        self.assertIs(result['diagnostic_only'], expected)
        for frame in result['frames']:
            self.assertEqual(frame['records'], 6)
            self.assertIs(frame['methods'][s1.DINO]['diagnostic_only'], expected)
        flags = [r['diagnostic_only'] for r in result['paired_differences']
                 if r['class_id'] == 42 and r['left'] == s1.DINO]
        self.assertEqual(flags, [expected] * 5)

    def test_batch_parity_and_relabel(self):
        a = self.invoke('first', ['2'], single=True, mask=['--valid-mask', self.mask[-1]])
        b = self.invoke('second', ['7'], single=True, mask=[])
        batch = self.invoke('both')
        self.assertEqual((batch['status'], batch['records']), ('completed', 12))
        self.assert_dino_diagnostics(batch, True)  # Unbound checkpoint origin.
        self.assertEqual([f['image_id'] for f in batch['frames']], [7, 2])
        self.assertEqual([f['grid']['known_pixels'] for f in batch['frames']], [23, 22])
        self.assert_parity(batch['frames'][0], b)
        self.assert_parity(batch['frames'][1], a)
        self.assertNotEqual(a['rgb_sha256'], b['rgb_sha256'])
        for row in batch['classes']:
            if row['status'] == 'evaluated':
                self.assertEqual(row['valid_pixels'], 22 if row['image_id'] == 2 else 23)
                if row['segmenter'] in (s1.REFINED, s1.YOLOE_REFINED):
                    self.assertEqual(row['fn_inside_boxes'] + row['fn_outside_boxes'], row['fn'])
        self.fixture.coco['annotations'].pop()
        atomic_json(self.root / 'coco.json', self.fixture.coco)
        changed = self.invoke('relabeled', resume='both')
        self.assertEqual(changed['counts']['reused'], 0)
        for old, new in zip(batch['frames'], changed['frames']):
            self.assertNotEqual(old['input_cache_key'], new['input_cache_key'])
            for method, saved in old['methods'].items():
                for field in ('cache_key', 'artifact_sha256', 'proposals_sha256'):
                    self.assertEqual(saved.get(field), new['methods'][method].get(field))
        before, after = [next(r for r in summary['classes'] if r['image_id'] == 7
                              and r['segmenter'] == 'gla_clip' and r['class_id'] == 42)
                         for summary in (batch, changed)]
        self.assertEqual((before['fn'], after['fn']), (1, 0))


    def test_interruption_retry_and_corrupt_archive(self):
        def stop(kind, rgb):
            if kind == s1.DINO and rgb[1, 4, 0] == 255:
                raise KeyboardInterrupt

        partial = self.invoke('partial', fault=stop, code=130)
        self.assertEqual(partial['status'], 'interrupted')
        self.assertEqual([r['status'] for r in partial['frames']], ['completed', 'interrupted'])
        path = self.root / 'partial/run.json'
        original = sha256(path)
        self.fixture.calls.clear()
        resumed = self.invoke('continued', resume='partial')
        self.assertEqual(original, sha256(path))
        self.assertEqual(resumed['counts']['reused'], 1)
        self.assertEqual((resumed['status'], resumed['records']), ('completed', 12))
        self.assertEqual([f['reused'] for f in resumed['frames']], [True, False])
        self.assertEqual({h for _, _, h in self.fixture.calls}, {hash_array(self.fixture.rgb)})
        verify = s1._frame_result

        def stop_readback(folder, run, image, *args):
            if image['image_id'] == 2:
                raise KeyboardInterrupt
            return verify(folder, run, image, *args)

        for label, parent in [('readback-stop', None), ('linked-stop', 'continued')]:
            self.fixture.calls.clear()
            with patch.object(s1, '_frame_result', stop_readback):
                checked = self.invoke(label, resume=parent, code=130)
            self.assertEqual(len(self.fixture.calls), 0 if parent else 8)
            self.assertEqual((checked['status'], checked['records']), ('interrupted', 6))
            self.assertFalse(checked['comparison_complete'])
            counts = checked['counts']
            self.assertEqual((counts['requested'], counts['attempted'], counts['completed'],
                              counts['interrupted']), (2, 2, 1, 1))
            first, second = checked['frames']
            self.assertEqual((first['image_id'], first['status']), (7, 'completed'))
            self.assertEqual((second['image_id'], second['status']), (2, 'interrupted'))
            self.assertEqual((second['records'], second['reused']), (0, False))
            self.assertIn('verification', second['reason'])
            self.assertEqual(checked['classes'], [r for r in resumed['classes']
                                                  if r['image_id'] == 7])
            for method in checked['methods']:
                self.assertEqual((method['completed'], method['interrupted'],
                                  method['not_attempted']), (1, 1, 0))
            events = (self.root / label / 'events.jsonl').read_text().splitlines()
            links = [e for e in map(json.loads, events) if e['event_type'] == 'frame_linked']
            self.assertEqual(len(links), 2)
            for frame, link in zip(checked['frames'], links):
                for field in ('image_id', 'run_path', 'run_sha256'):
                    self.assertEqual(frame[field], link[field])
                self.assertEqual(sha256(frame['run_path']), frame['run_sha256'])

        self.fixture.calls.clear()
        retry = self.invoke('verified-retry', resume='readback-stop')
        self.assertEqual([f['reused'] for f in retry['frames']], [True, False])
        self.assertEqual((retry['records'], retry['classes']), (12, resumed['classes']))
        self.assertEqual({h for _, _, h in self.fixture.calls}, {hash_array(self.fixture.rgb)})

        source = Path(resumed['frames'][0]['run_path']).parent
        archive = Path(self.units(source)[s1.GLA]['cache_artifact'])
        archive.write_bytes(b'corrupt fixture')
        recovered = self.invoke('retry', resume='continued', code=1)
        self.assertEqual(archive.read_bytes(), b'corrupt fixture')
        self.assertEqual(recovered['counts']['reused'], 1)
        self.assertIn('SHA-256 mismatch', recovered['frames'][0]['reason']['integrity'])
        self.assertEqual([f['reused'] for f in recovered['frames']], [False, True])
        self.assertEqual(recovered['records'], 12)
        self.assertFalse(recovered['comparison_complete'])

    def test_interruption_before_second_frame_leaves_it_unattempted(self):
        def stop(kind, rgb):
            if kind == s1.DINO:
                raise KeyboardInterrupt

        result = self.invoke('early-stop', fault=stop, code=130)
        self.assertEqual([f['image_id'] for f in result['frames']], [7])
        self.assertEqual((result['counts']['attempted'], result['counts']['interrupted']), (1, 1))
        self.assertTrue(all(m['not_attempted'] == 1 for m in result['methods']))

    def test_one_worker_failure_and_matched_deltas(self):
        def fail(kind, rgb):
            if kind == s1.GLA and rgb[1, 4, 0] == 160:
                raise RuntimeError('fixture lost GLA-CLIP')

        result = self.invoke('missing', code=1, fault=fail)
        self.assertEqual((result['status'], result['records']), ('incomplete', 11))
        self.assertEqual(result['counts']['failed'], 1)
        self.assertIn('fixture lost GLA-CLIP', result['frames'][0]['reason'][s1.GLA])
        gla, = [m for m in result['methods'] if m['segmenter'] == s1.GLA]
        self.assertEqual((gla['completed'], gla['failed'], gla['failure_fraction']), (1, 1, .5))
        self.assertIsNone(gla['peak_memory_bytes'])
        for r in result['classes']:
            self.assertFalse(r['segmenter'] == s1.GLA and r['image_id'] == 7)
            if r['status'] == 'evaluated':
                self.assertEqual(r['valid_pixels'], 23 if r['image_id'] == 7 else 22)
        pair, = [p for p in result['paired_differences'] if p['left'] == s1.GLA
                 and p['right'] == 'sam3' and p['class_id'] == 42]
        self.assertEqual((pair['frame_count'], pair['right_only'], pair['delta_f1']), (1, 1, -.5))
        other, = [p for p in result['paired_differences'] if p['left'] == 'sam3'
                  and p['right'] == s1.REFINED and p['class_id'] == 42]
        self.assertEqual(other['frame_count'], 2)
        self.assertEqual(len(result['paired_differences']), 15 * 4)

    def test_building_weights_and_match_before_grouping(self):
        def row(image, building, method, tp, fn):
            return dict(image_id=image, building_id=building, segmenter=method,
                        class_id=42, status='evaluated', tp=tp, fp=0, fn=fn, tn=0,
                        covered_known_pixels=tp + fn, valid_pixels=tp + fn, diagnostic_only=False)

        rows = [row(1, 'a', s1.DINO, 9, 0), row(2, 'a', s1.DINO, 0, 1),
                row(3, 'b', s1.DINO, 0, 1), row(2, 'a', 'sam3', 1, 0),
                row(3, 'b', 'sam3', 0, 1), row(4, None, 'sam3', 99, 0)]
        result = s1._batch_metrics(rows, [dict(id=42, name='DEFECT')])
        dino = result['per_class'][0]
        self.assertEqual((dino['frame_count'], dino['building_count']), (3, 2))
        self.assertAlmostEqual(dino['f1'], 9 / 19)
        self.assertAlmostEqual(dino['iou'], .45)
        pair, = [p for p in result['paired_differences']
                 if p['left'] == s1.DINO and p['right'] == 'sam3']
        self.assertEqual((pair['frame_count'], pair['building_count'], pair['left_only']),
                         (2, 2, 1))
        self.assertEqual((pair['delta_f1'], pair['delta_iou']), (.5, .5))


    def test_selection_rejected_before_workers(self):
        with patch.object(s1.remote, 'preflight_remote') as preflight, \
                patch.object(s1.remote.SemanticPool, 'detect_boxes') as detector:
            for name, kwargs in [
                    ('empty', dict(ids=[])), ('repeated', dict(ids=['2', '2'])),
                    ('test', dict(split='test')),
                    ('two-splits', dict(options=self.options + ['--split', 'val'])),
                    ('unequal', dict(options=self.options[:-1] + ['1'])),
                    ('zero', dict(options=self.options[:-1] + ['0'])),
                    ('no-gla', dict(options=self.options[1:])),
                    ('no-lposs', dict(options=self.options[:1] + self.options[3:])),
                    ('no-yoloe', dict(options=self.options[:3])),
                    ('wrong-mask', dict(ids=['7'])), ('double-mask', dict(mask=self.mask * 2))]:
                with self.subTest(name=name), self.assertRaises(SystemExit) as error:
                    self.invoke(name, **kwargs)
                self.assertEqual(error.exception.code, 2)
            for value in ('3', '02', '2 '):
                with self.subTest(value=value):
                    result = self.invoke(f'unknown-{value}', ['2', value], code=1)
                    self.assertIn('exactly one', result['reason'])
            self.images[1]['split'] = 'train'
            self.write_images()
            result = self.invoke('mixed', ['2', '7'], code=1)
            self.assertIn('exactly one', result['reason'])
            self.images[1]['image_id'] = '2'
            self.write_images()
            self.assertIn('duplicate_image_id', self.invoke('ambiguous', code=1)['reason'])
            preflight.assert_not_called()
            detector.assert_not_called()
            self.assertFalse(self.fixture.calls)

    def test_origin_and_unsupported_vs_empty(self):
        self.fixture.bind_training_image()
        result = self.invoke('overlap', ['2'])
        self.assert_dino_diagnostics(result, True)
        frame, = result['frames']
        audit = frame['checkpoint_origin_audit']
        match, = audit['train_overlap_by_current_split']['val']
        self.assertEqual(match['matched_on'], ['building_id', 'view_id', 'sha256'])
        empty, = [r for r in result['classes'] if r['segmenter'] == 'sam3' and r['class_id'] == 57]
        self.assertEqual((empty['status'], empty['tp'], empty['fp'], empty['fn']),
                         ('evaluated', 0, 0, 0))
        self.assertIsNone(empty['f1'])
        self.assertIsNone(empty['iou'])
        self.assertTrue(empty['undefined_reason'])
        missing, = [r for r in result['classes']
                    if r['segmenter'] == s1.DINO and r['class_id'] == 57]
        self.assertEqual(missing['status'], 'unsupported_class')
        self.assertIsNone(missing['tp'])
        self.fixture.bind_training_image(building_id='other', view_id='other', sha256='a' * 64)
        clean = self.invoke('independent', ['2'], resume='overlap')
        self.assertEqual(clean['counts']['reused'], 0)
        self.assert_dino_diagnostics(clean, False)

    def test_unreviewed_train_and_all_unknown(self):
        self.images[0].update(split='train', building_id=None, metadata_status='unreviewed')
        self.write_images()
        result = self.invoke('auxiliary', ['2'], split='train')
        self.assertEqual(result['unknown_building_image_ids'], [2])
        self.assertFalse(result['per_building'])
        self.assertTrue(result['diagnostic_only'])
        self.assertTrue(all(r['building_id'] is None for r in result['classes']))
        self.fixture.coco['annotations'] = []
        atomic_json(self.root / 'coco.json', self.fixture.coco)
        empty = self.invoke('unknown', ['7'], mask=[], code=2)
        self.assertEqual((empty['status'], empty['records']), ('incomplete', 6))
        self.assertEqual(empty['frames'][0]['grid']['known_pixels'], 0)
        self.assertEqual(empty['frames'][0]['reason'], 'No common evaluable classes')
        self.assertFalse(empty['per_building'])
        self.assertTrue(all(r['f1'] is None and r['undefined_reason'] for r in empty['classes']))

    def test_conflict_and_resource_gap_keep_controls(self):
        self.fixture.config['segmenters'][s1.DINO]['confidence'] = .4
        (self.root / 'gla/clip.pt').rename(self.root / 'unavailable')
        result = self.invoke('blocked', ['2'], code=2)
        self.assertEqual((result['counts']['unavailable'], result['records']), (1, 4))
        reasons = result['frames'][0]['reason']
        self.assertIn('confidence', reasons[s1.DINO])
        self.assertIn('clip.pt', reasons[s1.GLA])
        self.assertEqual({r['segmenter'] for r in result['classes']},
                         {'lposs_stock', 'sam3', s1.REFINED, s1.YOLOE_REFINED})


    def test_resume_checks_mask_and_shared_source(self):
        initial = self.invoke('baseline', ['2'])
        self.fixture.calls.clear()
        cached = self.invoke('cached', ['2'], resume='baseline')
        self.assertFalse(self.fixture.calls)
        self.assertEqual(cached['counts']['reused'], 1)
        self.assertEqual(cached['classes'], initial['classes'])
        self.assertTrue(all(r['elapsed_seconds'] is None for r in cached['methods']))
        mask = np.load(self.mask[-1])
        mask[1, 4] = False
        np.save(self.mask[-1], mask)
        changed = self.invoke('mask-change', ['2'], resume='cached')
        before, after = initial['frames'][0], changed['frames'][0]
        self.assertFalse(after['reused'])
        self.assertEqual(after['grid']['known_pixels'], 21)
        self.assertNotEqual(before['input_cache_key'], after['input_cache_key'])
        for name in s1.BATCH_METHODS:
            self.assertEqual(before['methods'][name]['cache_key'],
                             after['methods'][name]['cache_key'])

        def integrated(path):
            return '0' * 64 if Path(path).name == 'robustness_run.py' else sha256(path)

        with patch.object(routes, 'sha256', integrated):
            new = self.invoke('code-change', ['2'], resume='mask-change')
        self.assertFalse(new['frames'][0]['reused'])
        events = (self.root / 'code-change/events.jsonl').read_text()
        self.assertIn('source_sha256 changed', events)


    def test_bad_mask_is_local_and_manifest_conflict_blocks_dino(self):
        path = self.root / 'other.npy'
        np.save(path, np.ones((7, 4), bool))
        masks = self.mask + ['--valid-mask', '7', str(path)]
        dino = self.fixture.config['segmenters'][s1.DINO]
        dino['current_manifest'] = str(self.root / 'coco.json')
        result = self.invoke('bad-input', mask=masks, code=1)
        bad, other = result['frames']
        self.assertIn('boolean validity mask', bad['reason'])
        self.assertEqual(bad['records'], 0)
        self.assertEqual(other['grid']['known_pixels'], 22)
        self.assertEqual(other['records'], 5)
        self.assertIn('current_manifest', other['reason'][s1.DINO])
        self.assertEqual({h for _, _, h in self.fixture.calls}, {hash_array(self.fixture.rgb)})

    def assert_rejected_method(self, result, key, name):
        self.assertEqual(result['status'], 'incomplete')
        self.assertFalse(result['comparison_complete'])
        frame, = [f for f in result['frames'] if f['image_id'] == key]
        self.assertEqual((frame['status'], frame['exit_code'], frame['records']), ('failed', 1, 5))
        self.assertFalse(frame['reused'])
        self.assertEqual(frame['methods'][name]['status'], 'failed')
        self.assertEqual({r['segmenter'] for r in result['classes'] if r['image_id'] == key},
                         set(s1.BATCH_METHODS) - {name})
        self.assertEqual({m for m, r in frame['methods'].items() if r['status'] == 'completed'},
                         set(s1.BATCH_METHODS) - {name})
        return frame['methods'][name]['reason']

    @staticmethod
    def gla_sam_pair(result):
        pair, = [r for r in result['paired_differences'] if r['class_id'] == 42
                 and r['left'] == s1.GLA and r['right'] == 'sam3']
        return pair

    def test_cache_bindings_match_original_records_and_owners(self):
        committed = {}
        put = Cache.put

        def capture(cache, *args, **kwargs):
            record = put(cache, *args, **kwargs)
            committed[record['cache_key']] = copy.deepcopy(record)
            return record

        with patch.object(Cache, 'put', capture):
            clean = self.invoke('bound', ['2'])
        frame, = clean['frames']
        folder = Path(frame['run_path']).parent
        bindings = read_json(frame['run_path'])['evidence_bindings']
        methods = frame['methods']
        owners = {methods[name]['cache_key']: name for name in s1.BATCH_METHODS}
        owners[frame['input_cache_key']] = None
        owners[methods[s1.YOLOE_REFINED]['yoloe_cache_key']] = s1.YOLOE_REFINED
        self.assertEqual(len(owners), 8)
        self.assertEqual(set(committed), set(owners))
        for key, owner in owners.items():
            record = committed[key]
            marker = f'cache/records/{key}.json'
            archive = f'cache/objects/{key}.npz'
            self.assertEqual(read_json(folder / marker), record)
            self.assertEqual(bindings[marker], dict(owner=owner, digest=digest(record)))
            self.assertEqual(sha256(folder / archive), record['artifact_sha256'])
            self.assertEqual(bindings[archive],
                             dict(owner=owner, digest=record['artifact_sha256']))

    @staticmethod
    def file_hashes(root):
        return {p: sha256(p) for p in root.rglob('*') if p.is_file()}

    def test_native_marker_changed_or_missing_before_inventory(self):
        self.fixture.bind_training_image(building_id='separate', view_id='new', sha256='e' * 64)
        control = self.invoke('control', ['2'], single=True, mask=['--valid-mask', self.mask[-1]])
        self.assertNotIn('evidence_bindings', control)

        def damage(kind, rgb):
            if kind != 'sam3' or rgb[1, 4, 0] != 255:
                return
            key = self.units(folder)[s1.DINO]['cache_key']
            path = folder / 'cache/records' / (key + '.json')
            if case == 'removed':
                path.unlink()
            else:
                data = path.read_bytes()
                self.assertEqual(data.count(b'"confidence": 0.5'), 1)
                path.write_bytes(data.replace(b'"confidence": 0.5', b'"confidence": 0.9'))

        for case, ids in [('edited', ['2']), ('removed', ['2', '7'])]:
            with self.subTest(case=case):
                source = self.root / case
                folder = source / 'frames/000001'
                bad = self.invoke(case, ids, fault=damage, code=1)
                reason = self.assert_rejected_method(bad, 2, s1.DINO)
                unit = self.units(folder)[s1.DINO]
                marker = 'cache/records/' + unit['cache_key'] + '.json'
                self.assertIn(str(folder / marker), reason)
                inventory = read_json(folder / 'run.json')['artifact_sha256']
                self.assertEqual(unit['confidence'], .5)
                if case == 'edited':
                    self.assertEqual(read_json(folder / marker)['spec']['confidence'], .9)
                    self.assertEqual(inventory[marker], sha256(folder / marker))
                else:
                    self.assertNotIn(marker, inventory)
                    self.assertFalse((folder / marker).exists())
                self.assertEqual(bad['records'], 6 * len(ids) - 1)
                self.assertFalse(any(p['building_id'] == 'a' and p['left'] == s1.DINO
                                     for p in bad['paired_by_building']))
                pairs = [p['frame_count'] for p in bad['paired_differences']
                         if p['left'] == s1.DINO and p['class_id'] == 42]
                self.assertEqual(pairs, [len(ids) - 1] * 5)

                before = self.file_hashes(source)
                self.fixture.calls.clear()
                retry = self.invoke(case + '-retry', ids, resume=case)
                self.assertEqual(len(self.fixture.calls), 4)
                self.assertEqual(retry['records'], 6 * len(ids))
                self.assertEqual([f['reused'] for f in retry['frames']],
                                 [key != '2' for key in ids])
                restored = Path(retry['frames'][0]['run_path']).parent
                self.assertEqual(read_json(restored / marker)['spec']['confidence'], .5)
                self.assert_parity(retry['frames'][0], control)
                self.fixture.calls.clear()
                clean = self.invoke(case + '-clean', ids, resume=case + '-retry')
                self.assertEqual(clean['counts']['reused'], len(ids))
                self.assertFalse(self.fixture.calls)
                self.assertEqual(clean['classes'], retry['classes'])
                self.assertEqual(self.file_hashes(source), before)

    def test_missing_native_marker_discovered_on_resume(self):
        original = self.invoke('initial', ['2'])
        frame, = original['frames']
        key = frame['methods'][s1.DINO]['cache_key']
        path = Path(frame['run_path']).parent / 'cache/records' / (key + '.json')
        path.unlink()
        before = self.file_hashes(self.root / 'initial')
        self.fixture.calls.clear()
        result = self.invoke('discovery', ['2'], resume='initial', code=1)
        self.assertIn(str(path), result['frames'][0]['reason']['integrity'])
        self.assertEqual((result['status'], result['records']), ('incomplete', 6))
        self.assertFalse(result['comparison_complete'])
        self.assertEqual((result['counts']['reused'], len(self.fixture.calls)), (0, 4))
        self.assertEqual(result['classes'], original['classes'])
        self.assertEqual(self.file_hashes(self.root / 'initial'), before)

    def test_published_counts_are_bound_before_next_worker(self):
        self.fixture.bind_training_image(building_id='separate', view_id='new', sha256='e' * 64)
        folder = self.root / 'first/frames/000001'

        def change_unit(kind, rgb):
            if kind == 'sam3':
                unit = self.units(folder)[s1.GLA]
                path = folder / 'units' / (unit['unit_id'] + '.json')
                data = path.read_bytes()
                self.assertEqual(data.count(b'"tp": 1,'), 1)
                path.write_bytes(data.replace(b'"tp": 1,', b'"tp": 0,', 1))

        bad = self.invoke('first', ['2'], code=1, fault=change_unit)
        reason = self.assert_rejected_method(bad, 2, s1.GLA)
        self.assertIn('unit', reason.lower())
        self.assertEqual(self.gla_sam_pair(bad)['frame_count'], 0)
        self.assertFalse(any(r['segmenter'] == s1.GLA for r in bad['per_building']))
        unit = self.units(folder)[s1.GLA]
        relative = 'units/' + unit['unit_id'] + '.json'
        inventory = read_json(folder / 'run.json')['artifact_sha256']
        self.assertEqual(inventory[relative], sha256(folder / relative))
        self.assertEqual(next(r for r in unit['metrics'] if r['class_id'] == 42)['tp'], 0)
        original, = [r for r in read_json(folder / 'metrics.json')['classes']
                     if r['segmenter'] == s1.GLA and r['class_id'] == 42]
        self.assertEqual(original['tp'], 1)

        self.fixture.calls.clear()
        repaired = self.invoke('retry', ['2'], resume='first')
        self.assertTrue(self.fixture.calls)
        self.assertEqual((repaired['counts']['reused'], repaired['records']), (0, 6))
        self.assertEqual(repaired['frames'][0]['methods'][s1.GLA]['cache_key'], unit['cache_key'])
        for field in ('classes', 'per_building'):
            row, = [r for r in repaired[field] if r['class_id'] == 42 and r['segmenter'] == s1.GLA]
            self.assertEqual((row['tp'], row['fp'], row['fn'], row['f1'], row['iou']),
                             (1, 1, 1, .5, 1 / 3))
        pair = self.gla_sam_pair(repaired)
        self.assertEqual((pair['delta_f1'], pair['delta_iou']), (-.5, -1 / 3))

    def test_late_archive_damage_on_fresh_and_reused_frames(self):
        def damage(folder, action):
            def inject(kind, rgb):
                if kind == s1.DINO and rgb[1, 4, 0] == 255:
                    action(Path(self.units(folder)[s1.GLA]['cache_artifact']))

            return inject

        def check(result):
            reason = self.assert_rejected_method(result, 7, s1.GLA)
            self.assertIn('.npz', reason)
            self.assertEqual(result['records'], 11)
            self.assertEqual(result['frames'][1]['records'], 6)
            method, = [m for m in result['methods'] if m['segmenter'] == s1.GLA]
            self.assertEqual((method['completed'], method['failure_fraction']), (1, .5))
            gla, = [r for r in result['per_class'] if r['segmenter'] == s1.GLA
                    and r['class_id'] == 42]
            self.assertEqual((gla['frame_count'], gla['building_count']), (1, 1))
            matches = [p['frame_count'] for p in result['paired_differences']
                       if p['class_id'] == 42 and s1.GLA in (p['left'], p['right'])]
            self.assertEqual(matches, [1] * 5)
            pair = self.gla_sam_pair(result)
            self.assertEqual((pair['frame_count'], pair['right_only'], pair['delta_f1']),
                             (1, 1, -.5))
            self.assertEqual({r['building_id'] for r in result['paired_by_building']
                              if s1.GLA in (r['left'], r['right'])}, {'a'})

        folder = self.root / 'batch/frames/000001'
        truncate = damage(folder, lambda path: path.write_bytes(b'truncated'))
        check(self.invoke('batch', code=1, fault=truncate))
        repaired = self.invoke('repaired', resume='batch')
        self.assertEqual([r['reused'] for r in repaired['frames']], [False, True])
        folder = Path(repaired['frames'][0]['run_path']).parent
        before = sha256(folder / 'run.json')
        # Only frame 2 needs prediction. Frame 7 now points outside the new run.
        mask = np.load(self.mask[-1])
        mask[2, 4] = False
        np.save(self.mask[-1], mask)
        remove = damage(folder, Path.unlink)
        result = self.invoke('external', resume='repaired', code=1, fault=remove)
        check(result)
        methods = result['frames'][0]['methods']
        self.assertIsNone(methods[s1.GLA]['elapsed_seconds'])
        self.assertEqual(sum(m.get('reused', False) for m in methods.values()), 5)
        self.assertEqual(Path(result['frames'][0]['run_path']).parent, folder)
        self.assertEqual(sha256(folder / 'run.json'), before)
        self.assertFalse(Path(self.units(folder)[s1.GLA]['cache_artifact']).exists())

    def assert_refinement_counts(self, result, name):
        row, = [r for r in result['classes'] if r['segmenter'] == name
                and r['image_id'] == 2 and r['class_id'] == 42]
        self.assertEqual((row['tp'], row['fp'], row['fn']), (1, 1, 1))
        self.assertEqual((row['gt_positive_pixels_reached'], row['fn_inside_boxes'],
                          row['fn_outside_boxes']), (1, 0, 1))

    def test_shared_input_archive_bound_before_sam_and_clean_resume(self):
        folder = self.root / 'input/frames/000002'
        cache = folder / 'cache'

        def truncate(kind, rgb):
            if kind == 'sam3' and rgb[1, 4, 0] == 255:
                marker, = [p for p in (cache / 'records').glob('*.json')
                           if read_json(p)['spec']['stage'] == 's1_frame']
                (cache / read_json(marker)['artifact_path']).write_bytes(b'truncated')

        bad = self.invoke('input', code=1, fault=truncate)
        good, damaged = bad['frames']
        archive = cache / 'objects' / (damaged['input_cache_key'] + '.npz')
        self.assertEqual((bad['status'], bad['comparison_complete']), ('incomplete', False))
        self.assertEqual((bad['records'], good['image_id'], good['records']), (6, 7, 6))
        self.assertEqual((damaged['image_id'], damaged['records'], damaged['exit_code']),
                         (2, 0, 1))
        self.assertEqual({r['image_id'] for r in bad['classes']}, {7})
        for method in damaged['methods'].values():
            self.assertEqual(method['status'], 'failed')
            self.assertIn('shared input', method['reason'])
            self.assertIn(str(archive), method['reason'])
        self.assertEqual({p['building_id'] for p in bad['paired_by_building']}, {'b'})

        repaired = self.invoke('input-retry', resume='input')
        self.assertEqual(archive.read_bytes(), b'truncated')
        self.assertEqual([f['reused'] for f in repaired['frames']], [True, False])
        self.assertEqual(repaired['records'], 12)
        self.assert_refinement_counts(repaired, s1.REFINED)
        self.fixture.calls.clear()
        clean = self.invoke('clean', resume='input-retry')
        self.assertEqual(clean['counts']['reused'], 2)
        self.assertEqual(clean['classes'], repaired['classes'])
        self.assertFalse(self.fixture.calls)

    def check_refinement_damage(self, name, change):
        folder = self.root / 'first/frames/000001'
        refine = routes.SemanticPool.refine_boxes
        changed = []

        def after_refinement(pool, options, vocabulary, rgb, batch):
            result = refine(pool, options, vocabulary, rgb, batch)
            if 'yoloe_sha256' in batch:
                changed.append(change(folder))
            return result

        with patch.object(routes.SemanticPool, 'refine_boxes', after_refinement):
            bad = self.invoke('first', ['2'], code=1)
        path, = changed
        observed = sha256(path)
        inventory = read_json(folder / 'run.json')['artifact_sha256']
        self.assertEqual(inventory[str(path.relative_to(folder))], observed)
        reason = self.assert_rejected_method(bad, 2, name)
        self.assertIn(str(path), reason)
        self.assertFalse(any(r['segmenter'] == name for r in bad['per_building']))
        self.assertFalse(any(name in (p['left'], p['right']) for p in bad['paired_by_building']))
        self.fixture.calls.clear()
        retry = self.invoke('retry', ['2'], resume='first')
        self.assertTrue(self.fixture.calls)
        self.assertEqual((retry['records'], retry['counts']['reused']), (6, 0))
        self.assertEqual(sha256(path), observed)
        self.assert_refinement_counts(retry, name)
        return Path(retry['frames'][0]['run_path']).parent

    def test_detector_archive_changed_after_geometry_request(self):
        def truncate(folder):
            marker, archive = self.fixture._detector_paths(folder)
            self.assertEqual(sha256(archive), read_json(marker)['artifact_sha256'])
            archive.write_bytes(b'truncated')
            return archive

        folder = self.check_refinement_damage(s1.YOLOE_REFINED, truncate)
        marker, archive = self.fixture._detector_paths(folder)
        self.assertEqual(sha256(archive), read_json(marker)['artifact_sha256'])

    def test_changed_lposs_box_invalidates_only_its_refinement(self):
        def move_box(folder):
            path = folder / 'proposals.json'
            box = read_json(path)['boxes'][0]
            self.assertEqual((box['class_id'], box['xyxy']), (42, [2, 1, 5, 3]))
            data = path.read_bytes()
            offset = data.index(b'2', data.index(b'"xyxy":'))
            path.write_bytes(data[:offset] + b'1' + data[offset + 1:])
            self.assertEqual(read_json(path)['boxes'][0]['xyxy'], [1, 1, 5, 3])
            return path

        folder = self.check_refinement_damage(s1.REFINED, move_box)
        self.assertEqual(read_json(folder / 'proposals.json')['boxes'][0]['xyxy'], [2, 1, 5, 3])

    def test_yoloe_evidence_changed_or_missing_before_inventory(self):
        finish = s1.finish_record

        def close(folder, record, status):
            marker, archive = self.fixture._detector_paths(folder)
            path = {'marker': marker, 'archive': archive, 'boxes': folder / 'yoloe_proposals.json',
                    'raw': folder / 'yoloe_detections.json'}[case]
            if case == 'raw':
                payload = read_json(path)
                self.assertTrue(payload['raw_detections'])
                atomic_json(path, dict(payload, raw_detections=[]))
            else:
                path.unlink()
            finish(folder, record, status)

        for case in ('marker', 'archive', 'boxes', 'raw'):
            with self.subTest(case=case), patch.object(s1, 'finish_record', close):
                bad = self.invoke(case, ['2'], code=1)
                reason = self.assert_rejected_method(bad, 2, s1.YOLOE_REFINED)
                self.assertIn('SHA-256 mismatch' if case == 'raw' else 'Missing', reason)

    def test_verified_empty_boxes_and_missing_link_on_resume(self):
        self.fixture.config['segmenters']['lposs_stock']['confidence'] = .99
        (self.root / 'detector/fixture.pt').write_text('empty')
        original = self.invoke('no-boxes', ['2'])
        folder = Path(original['frames'][0]['run_path']).parent
        for name in ('proposals.json', 'yoloe_proposals.json'):
            self.assertEqual(read_json(folder / name)['boxes'], [])
        for name in (s1.REFINED, s1.YOLOE_REFINED):
            row, = [r for r in original['classes']
                    if r['segmenter'] == name and r['class_id'] == 42]
            self.assertEqual((row['gt_positive_pixels_reached'], row['fn']), (0, 2))
        self.fixture.calls.clear()
        linked = self.invoke('linked', ['2'], resume='no-boxes')
        self.assertEqual((linked['records'], linked['counts']['reused']), (6, 1))
        self.assertFalse(self.fixture.calls)

        path = folder / 'proposals.json'
        path.unlink()
        repaired = self.invoke('discovery', ['2'], resume='linked', code=1)
        self.assertFalse(path.exists())
        self.assertTrue(self.fixture.calls)
        self.assertEqual((repaired['status'], repaired['records']), ('incomplete', 6))
        self.assertFalse(repaired['comparison_complete'])
        self.assertIn(str(path), repaired['frames'][0]['reason']['integrity'])
        self.assertIn(s1.REFINED, repaired['frames'][0]['reason']['integrity'])

    def test_fresh_dino_audit_must_match_training_origin(self):
        self.fixture.bind_training_image()
        predict = self.fixture.predict

        def conflict(*args):
            reply = predict(*args)
            audit = reply['metadata']['checkpoint_origin_audit']
            self.assertTrue(audit['known_checkpoint_train_holdout_overlap'])
            audit['checkpoint_train_holdout_identity_disjointness_verified'] = True
            return reply

        with patch.object(self.fixture, 'predict', conflict):
            result = self.invoke('contradiction', ['2'], code=1)
        reason = self.assert_rejected_method(result, 2, s1.DINO)
        self.assertIn('DINO', reason)
        self.assertIn('audit', reason)
        folder = Path(result['frames'][0]['run_path']).parent
        self.assertNotIn(s1.DINO, self.units(folder))
        self.assertFalse(any(s1.DINO in (p['left'], p['right'])
                             for p in result['paired_by_building']))


class VisualSupportTests(unittest.TestCase):
    text, one, five = s1.YOLOE_METHODS

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prepare(Path(tmp.name))

    def prepare(self, root):
        from PIL import Image

        self.root = root
        self.case = BatchComparisonTests()
        self.case.prepare_batch(root)
        self.coco = self.case.fixture.coco
        self.domain = self.case.fixture.config['vocabularies']['domain']
        self.manifest = root / 'support.json'
        self.weights = root / 'detector/fixture.pt'
        self.options = [*self.case.options, '--yoloe-visual-support', str(self.manifest)]
        self.ids = [88, 89, 90, 91, 92]
        for i, key in enumerate(self.ids):
            rgb = np.zeros((4, 7, 3), np.uint8)
            rgb[..., int(i >= 3)] = 230 + i
            path = root / f'train-{key}.png'
            Image.fromarray(rgb).save(path)
            self.case.images.append(dict(
                self.case.images[0], image_id=key, building_id=f'train-{key}', split='train',
                view_id=f'view-{key}', image_path=path.name, sha256=sha256(path)))
            self.coco['images'].append(dict(id=key, width=7, height=4))
            for a in self.coco['annotations'][:3]:
                self.coco['annotations'].append(dict(a, id=key * 10 + a['id'], image_id=key))
        self.freeze()

    def freeze(self, ids=None):
        self.case.write_images()
        atomic_json(self.root / 'coco.json', self.coco)
        data = PreparedData(self.root / 'dataset.json', splits=('train',))
        head = s1._project_head(self.domain, data.categories)
        frozen = s1.visual.freeze(data, head, {57: [], 42: self.ids if ids is None else ids,
                                               17: self.ids[:3]})
        atomic_json(self.manifest, frozen)

    def invoke(self, name, **kwargs):
        return self.case.invoke(name, options=self.options, **kwargs)

    def test_batch_reducer_reach_cost_and_resume(self):
        baseline = self.case.invoke('controls')
        batch = self.invoke('visual')
        self.assertEqual((batch['status'], batch['records']), ('completed', 16))
        comparison = batch['visual_comparison']
        self.assertEqual(comparison['exact_frame_classes'], 2)
        self.assertEqual(len(comparison['support_forwards']), 6)
        self.assertEqual(comparison['active_class_ids'][self.text], [57, 42, 17])
        self.assertTrue(comparison['class_sets_differ'])
        modes = comparison['support']['modes']
        self.assertEqual(modes[self.one]['active_class_ids'], [42, 17])
        self.assertEqual(modes[self.five]['active_class_ids'], [42])
        self.assertEqual([r['used'] for r in modes[self.five]['classes']], [0, 5, 0])
        self.assertEqual([r['available'] for r in modes[self.five]['classes']], [0, 5, 3])
        self.assertEqual([r['image_id'] for r in modes[self.five]['classes'][1]['examples']],
                         self.ids)
        totals = comparison['cost']
        self.assertEqual([totals[n]['support']['encoded'] for n in (self.one, self.five)], [2, 4])
        self.assertEqual([totals[n]['support']['reused'] for n in (self.one, self.five)], [2, 6])
        short = next(r for r in comparison['side_by_side'] if r['class_id'] == 17)
        self.assertFalse(short['exact'])
        self.assertEqual(short['modes'][self.five]['status'], 'unsupported_class')
        self.assertIsNone(short['modes'][self.five]['fn'])
        for control, frame in zip(baseline['frames'], batch['frames']):
            self.assertEqual(frame['records'], 8)
            for name in s1.BATCH_METHODS:
                old, new = control['methods'][name], frame['methods'][name]
                for field in ('cache_key', 'artifact_sha256', 'proposals_sha256'):
                    self.assertEqual(old.get(field), new.get(field), (name, field))
            folder = Path(frame['run_path']).parent
            units = self.case.units(folder)
            unit = units[self.five]
            row = next(r for r in unit['metrics'] if r['class_id'] == 42)
            self.assertEqual(row['object_recall_reason'], 'no verified instances')
            saved = folder / 'cache/objects'
            with np.load(saved / (unit['input_cache_key'] + '.npz')) as source:
                valid = source['valid']
                target = valid & ((source['packed'] & 2) != 0)
            with np.load(saved / (unit['yoloe_cache_key'] + '.npz')) as detector:
                np.testing.assert_array_equal(detector['support_vectors'],
                                              [[1, 0]] * 3 + [[0, 1]] * 2)
                np.testing.assert_allclose(detector['class_embeddings'][0, 0],
                                           np.array([3, 2]) / np.sqrt(13))
                union = detector['box_union'][1]
            with np.load(unit['cache_artifact']) as native:
                guess = native['predictions'][1] & valid
                np.testing.assert_array_equal(native['class_covered'][1], union)
            self.assertEqual((target.sum(), (target & union).sum(), union.sum()), (2, 1, 6))
            self.assertEqual((row['pixel_reach'], row['fn_outside_boxes']), (.5, 1))
            counts = [(target & guess).sum(), (guess & ~target).sum(), (target & ~guess).sum()]
            self.assertEqual(counts, [1, 1, 1])
            self.assertEqual(counts, [row[k] for k in ('tp', 'fp', 'fn')])
            self.assertEqual((row['f1'], row['iou']), (.5, 1 / 3))
        with patch.object(routes.SemanticPool, '_infer', side_effect=AssertionError), \
                patch.object(s1, '_attempt_frame', side_effect=AssertionError):
            reused = self.invoke('resume', resume='visual')
        self.assertEqual(reused['counts']['reused'], 2)
        self.assertEqual(reused['visual_comparison']['cost'][self.five]['support']['encoded'], 0)
        self.assertEqual(reused['classes'], batch['classes'])

    def test_text_visual_text_and_edge_masks(self):
        detector = adapters.yoloe
        rgb = self.case.fixture.rgb
        mask = np.zeros((4, 7), bool)
        with self.assertRaises(ValueError):
            detector.visual_inputs(rgb, mask)
        mask[3, 6] = True
        image, prompt = detector.visual_inputs(rgb, mask)
        self.assertEqual(image.shape, (1, 3, 640, 640))
        self.assertTrue(prompt[0, 0, 62, 79])
        self.assertFalse(prompt[..., :40, :].any())
        self.assertFalse(prompt[..., 63:, :].any())
        for invalid in ([], [[1, 0], [-1, 0]], [[0, 0]], [[np.inf, 0]], [[np.nan, 1]]):
            with self.assertRaises(ValueError):
                detector.reduce_visual(invalid)
        config = self.case.fixture.config['detectors']['yoloe']
        with patch.object(detector, '_load', ScriptedYOLOE), \
                patch.object(detector, '_class_tensor', lambda a, device: a):
            model = detector.Detector(config, self.domain)
            self.addCleanup(model.close)
            before, _ = model.detect_boxes(rgb)
            visual, info = model.detect_visual(rgb, np.array([[[1, 0]]], np.float32), [1])
            after, _ = model.detect_boxes(rgb)
        self.assertEqual(info['prompts'], ['object0'])
        self.assertEqual(len(visual['detections']), 1)
        self.assertEqual(detector.queries(self.domain)[1], [0, 1, 1, 2])
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])

    def test_invalid_manifest_and_cross_target_leakage(self):
        from PIL import Image

        original = read_json(self.manifest)
        with patch.object(s1, '_frame_checks') as preflight, \
                patch.object(routes.SemanticPool, '_infer') as infer:
            with self.assertRaises(SystemExit):
                self.invoke('train', split='train')
            with self.assertRaises(SystemExit):
                self.case.invoke('double', options=self.options + self.options[-2:])
            for i, replacement in enumerate(('88', 88., False, 7, 2, 89, 555)):
                document = copy.deepcopy(original)
                document['classes'][1]['examples'][0]['image_id'] = replacement
                atomic_json(self.manifest, document)
                self.assertFalse(self.invoke(f'bad-id-{i}', code=1)['inference_performed'])
            for i, field in enumerate(('category_id', 'name', 'rgb_sha256', 'mask_sha256')):
                document = copy.deepcopy(original)
                entry = document['classes'][1]
                (entry if field in entry else entry['examples'][0])[field] = 'mismatch'
                atomic_json(self.manifest, document)
                reason = self.invoke(f'bad-field-{i}', code=1)['reason']
                self.assertIn('domain channel' if field == 'category_id' else 'Frozen', reason)
            train = self.case.images[-1]
            clean = train.copy()
            # ID 2 is the second requested target, in a different view.
            for i, change in enumerate([
                    dict(metadata_status='unreviewed'), dict(view_id=None),
                    dict(view_id='front'), dict(building_id='a'),
                    dict(physical_building_id='A', view_id='courtyard'),
                    dict(source_image_id=2), dict(identity_review_pending=True),
                    dict(source_sha256=self.case.images[0]['sha256']),
                    dict(source_image_sha256={'source': self.case.images[0]['sha256']}),
                    dict(source_building_id='a'), dict(source_image_id=88)]):
                train.clear()
                train.update(clean, **change)
                self.case.write_images()
                frozen = dict(original, manifest_sha256=sha256(self.root / 'manifest.json'),
                              split_sha256=sha256(self.root / 'split.json'))
                atomic_json(self.manifest, frozen)
                result = self.invoke(f'bad-group-{i}', code=1)
                self.assertFalse(result['inference_performed'])
                if 'physical_building_id' in change:
                    self.assertIn('physical group', result['reason'])
                if change.get('source_image_id') == 2:
                    self.assertIn('overlaps VAL 2', result['reason'])
            train.clear()
            train.update(clean)
            # Same decoded RGB with another encoding and different opacity.
            path = self.root / train['image_path']
            Image.fromarray(self.case.fixture.rgb).save(path)
            train['sha256'] = sha256(path)
            self.assertNotEqual(train['sha256'], self.case.images[0]['sha256'])
            self.freeze()
            self.assertIn('overlaps VAL 2', self.invoke('pixels', code=1)['reason'])
            self.coco['annotations'] = [a for a in self.coco['annotations'] if a['image_id'] != 88]
            atomic_json(self.root / 'coco.json', self.coco)
            self.assertIn('nonempty', self.invoke('no-mask', code=1)['reason'])
            preflight.assert_not_called()
            infer.assert_not_called()

    def _ancestor(self, row, pixels):
        from PIL import Image

        path = self.root / '2026-12-21-ancestor.png'
        Image.fromarray(pixels).save(path)
        self.case.images.append(dict(row, image_id=777, image_path=path.name, sha256=sha256(path)))
        self.coco['images'].append(dict(id=777, width=7, height=4))
        self.freeze()
        return path

    def _link(self, row, **edges):
        # Keep the clean class mask and RGB bindings. Only the lineage metadata changed.
        row.update(is_derivative=True, **edges)
        self.case.write_images()
        frozen = read_json(self.manifest)
        frozen['manifest_sha256'] = sha256(self.root / 'manifest.json')
        atomic_json(self.manifest, frozen)

    def _distinct_ancestor(self):
        from PIL import Image

        row = self.case.images[-1]
        with Image.open(self.root / row['image_path']) as image:
            pixels = np.array(image)
        pixels[0, 0, 0] ^= 1
        path = self._ancestor(row, pixels)
        self._link(row, parent_image_id=777)
        return path

    def _assert_invalid_lineage(self, name, *details, resume=None):
        with patch.object(s1, '_frame_checks', wraps=s1._frame_checks) as preflight, \
                patch.object(s1, '_resume_frames', wraps=s1._resume_frames) as reuse:
            run = self.invoke(name, resume=resume, code=1)
        preflight.assert_not_called()
        reuse.assert_not_called()
        self.assertFalse(run['inference_performed'])
        self.assertEqual((run['status'], run['records']), ('failed', 0))
        self.assertFalse((self.root / name / 'batch.json').exists())
        for detail in details:
            self.assertIn(detail.casefold(), run['reason'].casefold())

    def test_train_ancestor_decodes_to_second_val_target(self):
        from PIL import Image

        row = self.case.images[-1]
        target = self.case.fixture.rgb
        pixels = target.copy()
        pixels[0, 0, 0] ^= 1
        child = self.root / row['image_path']
        Image.fromarray(pixels).save(child)
        row['sha256'] = sha256(child)
        source = self._ancestor(row, target)
        self.assertNotEqual(sha256(source), sha256(self.root / 'frame.png'))
        self.assertEqual((target != pixels).sum(), 1)
        self._link(row, parent_image_id=777)
        self._assert_invalid_lineage('copy', 'TRAIN 92', '777', 'VAL 2', 'RGB', hash_array(target))

    def test_missing_derivative_parent_rejected(self):
        self._link(self.case.images[-1], parent_image_id=777)
        self._assert_invalid_lineage('missing', 'unresolved', '92', '777')

    def test_changed_ancestor_prevents_resume(self):
        from PIL import Image

        path = self._distinct_ancestor()
        first = self.invoke('first')
        self.assertEqual(first['records'], 16)
        saved = self.case.file_hashes(self.root / 'first')
        Image.fromarray(self.case.fixture.rgb).save(path)
        self.assertNotEqual(sha256(path), self.case.images[-1]['sha256'])
        self._assert_invalid_lineage('changed', '777', path.name, 'hash mismatch', resume='first')
        self.assertEqual(saved, self.case.file_hashes(self.root / 'first'))

    def test_failed_detections_retain_support_cost(self):
        self.weights.write_text('fail-five')
        batch = self.invoke('cost', code=1)
        summary = batch['visual_comparison']
        self.assertEqual((batch['status'], batch['records']), ('incomplete', 14))
        self.assertEqual(summary['exact_frame_classes'], 0)
        self.assertFalse(any(r['segmenter'] == self.five for r in batch['classes']))
        forwards = [r for r in summary['support_forwards'] if r['mode'] == self.five]
        self.assertEqual([r['image_id'] for r in forwards], [89, 90, 91, 92])
        cost = summary['cost'][self.five]
        support = cost['support']
        self.assertEqual((support['encoded'], support['reused']), (4, 6))
        self.assertEqual(support['elapsed_seconds'], sum(r['elapsed_seconds'] for r in forwards))
        self.assertIsNone(support['peak_memory_bytes'])
        self.assertIsNone(cost['detector']['elapsed_seconds'])
        self.assertIsNone(cost['sam3']['elapsed_seconds'])
        self.assertEqual(cost['sam3']['prompts'], 0)
        for frame in batch['frames']:
            self.assertEqual(frame['methods'][self.five]['status'], 'failed')
            for name in (*s1.BATCH_METHODS, self.one):
                self.assertEqual(frame['methods'][name]['status'], 'completed')

    def test_clean_derivative_resume_and_missing_file(self):
        from PIL import Image

        path = self._distinct_ancestor()
        self.freeze()
        first = self.invoke('first')
        contract = read_json(self.root / 'first/experiment_contract.json')
        self.assertEqual(contract['inputs'][str(path)], sha256(path))
        example = contract['support']['resolved']['classes'][1]['examples'][-1]
        self.assertIn(sha256(path), example['identity']['hashes'])
        with Image.open(path) as image:
            self.assertIn(hash_array(np.array(image)), example['identity']['pixels'])
        with patch.object(s1, '_attempt_frame', side_effect=AssertionError), \
                patch.object(routes.SemanticPool, '_infer', side_effect=AssertionError):
            again = self.invoke('again', resume='first')
        self.assertEqual(again['classes'], first['classes'])
        self.assertEqual((again['counts']['reused'], again['records']), (2, 16))
        summary = again['visual_comparison']
        self.assertEqual(summary['exact_frame_classes'], 2)
        self.assertFalse(summary['support_forwards'])
        for name in (self.one, self.five):
            cost = summary['cost'][name]['support']
            self.assertEqual((cost['encoded'], cost['reused'], cost['elapsed_seconds']),
                             (0, 0, None))
        path.rename(self.root / '2026-12-21-moved.png')
        self._assert_invalid_lineage('gone', '777', path.name, 'missing', resume='first')

    def test_val_ancestor_by_hash_matches_train_rgb(self):
        from PIL import Image

        target = self.case.images[0]
        train = self.case.images[-1]
        with Image.open(self.root / train['image_path']) as image:
            rgba = np.array(image.convert('RGBA'))
        rgba[0, 0, 3] = 0
        path = self._ancestor(target, rgba)
        self.assertNotEqual(train['sha256'], sha256(path))
        self._link(target, parent_sha256=sha256(path))
        self._assert_invalid_lineage('reverse', 'VAL 2', '777', 'TRAIN 92', 'RGB')

    def test_each_ancestry_edge_must_resolve(self):
        row = self.case.images[-1]
        path = self._distinct_ancestor()
        self._link(row, parent_image_id=778, source_sha256=sha256(path))
        self._assert_invalid_lineage('missing-id', 'unresolved', '778')
        self._link(row, parent_image_id=777, source_sha256='1' * 64)
        self._assert_invalid_lineage('missing-hash', 'unresolved', '1' * 64)

    def test_ancestor_rechecked_at_publication(self):
        path = self._distinct_ancestor()

        def damage(kind, rgb):
            if kind == s1.DINO:
                path.write_bytes(b'changed during inference')

        batch = self.invoke('late-parent', ids=['2'], fault=damage, code=1)
        self.assertEqual((batch['status'], batch['records']), ('incomplete', 6))
        self.assertEqual({r['segmenter'] for r in batch['classes']}, set(s1.BATCH_METHODS))
        self.assertIn(path.name, batch['frames'][0]['reason']['integrity'])
        self.assertFalse(batch['visual_comparison']['exact_frame_classes'])

    def test_support_cost_survives_partial_encoding(self):
        encode_one = s1.visual.SupportBank._encode_one

        def fail_partway(bank, pool, options, vocabulary, example, category):
            if example['image_id'] == 91:
                raise RuntimeError('partial support failure')
            return encode_one(bank, pool, options, vocabulary, example, category)

        with patch.object(s1.visual.SupportBank, '_encode_one', fail_partway):
            batch = self.invoke('partial-support', ids=['2'], code=1)
        summary = batch['visual_comparison']
        forwards = [r for r in summary['support_forwards'] if r['mode'] == self.five]
        self.assertEqual([r['image_id'] for r in forwards], [89, 90])
        cost = summary['cost'][self.five]['support']
        self.assertEqual((cost['encoded'], cost['reused']), (2, 1))
        self.assertEqual(cost['elapsed_seconds'], sum(r['elapsed_seconds'] for r in forwards))
        self.assertEqual(batch['records'], 7)

    def test_unselected_ancestor_and_cyclic_lineage(self):
        source = self.case.images[-1]
        intermediate = dict(source, image_id=777, parent_image_id=2)
        self.case.images.append(intermediate)
        source['source_image_id'] = 777
        self.coco['images'].append(dict(id=777, width=7, height=4))
        atomic_json(self.root / 'coco.json', self.coco)
        with patch.object(s1, '_frame_checks') as preflight:
            for key, reason in ((2, 'overlaps VAL 2'), (92, 'Cyclic derivative')):
                intermediate['parent_image_id'] = key
                self.case.write_images()
                frozen = read_json(self.manifest)
                frozen['manifest_sha256'] = sha256(self.root / 'manifest.json')
                atomic_json(self.manifest, frozen)
                result = self.invoke(f'ancestor-{key}', code=1)
                self.assertIn(reason, result['reason'])
                self.assertFalse(result['inference_performed'])
            preflight.assert_not_called()

    def test_target_relabel_and_refrozen_support(self):
        before = self.invoke('before', ids=['2'])
        self.coco['annotations'].pop(2)
        atomic_json(self.root / 'coco.json', self.coco)
        with patch.object(routes.SemanticPool, '_infer', side_effect=AssertionError), \
                patch.object(s1, '_native_prediction', side_effect=AssertionError):
            relabeled = self.invoke('relabel', ids=['2'], resume='before')
        self.assertFalse(read_json(self.root / 'relabel/run.json')['inference_performed'])
        self.assertTrue(all(r['reused'] for r in relabeled['methods']))
        self.assertEqual(relabeled['counts']['reused'], 0)
        first, second = [b['frames'][0] for b in (before, relabeled)]
        self.assertNotEqual(first['input_cache_key'], second['input_cache_key'])
        for name in first['methods']:
            for field in ('cache_key', 'artifact_sha256', 'yoloe_cache_key', 'proposals_sha256'):
                self.assertEqual(first['methods'][name].get(field),
                                 second['methods'][name].get(field))
        self.assertEqual([next(r['fn'] for r in b['classes'] if r['class_id'] == 42
                               and r['segmenter'] == self.five) for b in (before, relabeled)],
                         [1, 0])
        self.coco['annotations'] = [a for a in self.coco['annotations'] if a['id'] != 883]
        atomic_json(self.root / 'coco.json', self.coco)
        with patch.object(s1, '_frame_checks') as check:
            self.assertIn('Frozen', self.invoke('stale', ids=['2'], code=1)['reason'])
            check.assert_not_called()
        self.freeze()
        changed = self.invoke('refrozen', ids=['2'], resume='relabel')
        self.assertEqual(changed['counts']['reused'], 0)
        for name, old in second['methods'].items():
            new = changed['frames'][0]['methods'][name]
            if name in s1.visual.MODES:
                for field in ('yoloe_cache_key', 'proposals_sha256', 'cache_key'):
                    self.assertNotEqual(old[field], new[field])
            else:
                self.assertEqual(old['cache_key'], new['cache_key'])

    def test_empty_edge_and_shortage(self):
        for mode in ('empty', 'edge'):
            self.weights.write_text(mode)
            result = self.invoke(mode, ids=['2'])
            row, = [r for r in result['classes']
                    if r['segmenter'] == self.one and r['class_id'] == 42]
            self.assertEqual((row['pixel_reach'], row['fn_outside_boxes']), (0, 2))
            self.assertEqual(row['covered_pixels'], int(mode == 'edge'))
        self.freeze(self.ids[:3])
        short = self.invoke('short', ids=['2'], code=2)
        self.assertEqual((short['status'], short['records']), ('incomplete', 7))
        self.assertEqual(short['frames'][0]['methods'][self.five]['status'], 'blocked')
        self.assertFalse(short['visual_comparison']['exact_frame_classes'])

    def test_worker_failure_and_interruption(self):
        self.weights.write_text('fail-five')
        failed = self.invoke('failed', ids=['2'], code=1)
        self.assertEqual((failed['status'], failed['records']), ('incomplete', 7))
        frame, = failed['frames']
        self.assertEqual(frame['methods'][self.five]['status'], 'failed')
        for name in s1.BATCH_METHODS:
            self.assertEqual(frame['methods'][name]['status'], 'completed')
        self.assertFalse(failed['visual_comparison']['exact_frame_classes'])
        self.assertFalse(any(self.five in (r['left'], r['right'])
                             for r in failed['paired_by_building']))
        with patch.object(routes.SemanticPool, 'encode_visual', side_effect=KeyboardInterrupt):
            stopped = self.invoke('stopped', code=130)
        self.assertEqual(stopped['status'], 'interrupted')

    def test_marker_before_refinement_and_on_resume(self):
        def damage(folder):
            key = read_json(folder / 'yoloe_visual_5_detections.json')['yoloe_cache_key']
            marker = folder / 'cache/records' / (key + '.json')
            record = read_json(marker)
            record['metadata']['elapsed_seconds'] += 1
            atomic_json(marker, record)

        def fault(kind, rgb):
            if kind == s1.DINO:
                damage(self.root / 'early/frames/000001')

        early = self.invoke('early', ids=['2'], fault=fault, code=1)
        self.assertEqual((early['status'], early['records']), ('incomplete', 7))
        self.assertFalse(early['visual_comparison']['exact_frame_classes'])
        self.assertNotIn(self.five, self.case.units(self.root / 'early/frames/000001'))
        clean = self.invoke('clean', ids=['2'])
        folder = Path(clean['frames'][0]['run_path']).parent
        damage(folder)
        retried = self.invoke('retry', ids=['2'], resume='clean', code=1)
        self.assertEqual(retried['status'], 'incomplete')
        self.assertEqual(retried['counts']['reused'], 0)
        self.assertNotEqual(retried['frames'][0]['run_path'], clean['frames'][0]['run_path'])
        self.assertIn('integrity', retried['frames'][0]['reason'])
        self.assertFalse(retried['visual_comparison']['exact_frame_classes'])

    def test_instance_match_and_conditional_boundary(self):
        for ann in self.coco['annotations'][:3]:
            ann['instance_id'] = ann['id']
        self.coco['annotations'][1]['segmentation'] = [[2, 1, 5, 1, 5, 3, 2, 3]]
        atomic_json(self.root / 'coco.json', self.coco)
        batch = self.invoke('instances', ids=['2'])
        row = next(r for r in batch['classes'] if r['segmenter'] == self.five
                   and r['class_id'] == 42)
        self.assertEqual((row['object_recall'], row['boundary_f1']), (.5, 1))
        self.assertEqual(row['matched_boxes'][0]['box_iou'], 1)
        self.assertIsNone(row['boundary_reason'])

    def test_prefer_distinct_groups_and_pool_physical_building(self):
        images = self.case.images
        for row in images[:2]:
            row['physical_building_id'] = 'target-block'
        for row in images[2:4]:
            row['physical_building_id'] = 'source-block'
        self.freeze()
        frozen = read_json(self.manifest)
        examples = frozen['classes'][1]['examples']
        self.assertEqual([e['image_id'] for e in examples], [88, 90, 91, 92, 89])
        batch = self.invoke('grouped')
        comparison = batch['visual_comparison']
        modes = comparison['support']['modes']
        first = modes[self.one]['classes'][1]['examples']
        self.assertEqual(first, modes[self.five]['classes'][1]['examples'][:1])
        for r in comparison['exact_three_way']['per_class']:
            self.assertEqual((r['class_id'], r['frame_count'], r['building_count']), (42, 2, 1))
        for r in comparison['exact_three_way']['paired_by_building']:
            self.assertEqual((r['building_id'], r['frame_count']), ('target-block', 2))

    def test_visual_marker_changed_before_publication(self):
        finish = s1.finish_record

        def damage(folder, run, status):
            if 'batch_id' in run:
                key = read_json(folder / 'yoloe_visual_1_detections.json')['yoloe_cache_key']
                path = folder / 'cache/records' / (key + '.json')
                record = read_json(path)
                record['spec']['visual']['active_channels'] = [0]
                atomic_json(path, record)
            finish(folder, run, status)

        with patch.object(s1, 'finish_record', damage):
            batch = self.invoke('late', ids=['2'], code=1)
        self.assertEqual((batch['status'], batch['records']), ('incomplete', 7))
        self.assertEqual(batch['frames'][0]['methods'][self.one]['status'], 'failed')
        self.assertFalse(batch['visual_comparison']['exact_three_way']['paired_by_building'])
        self.assertFalse(any(self.one in (p['left'], p['right'])
                             for p in batch['paired_by_building']))


class GridDiagnosticsTests(unittest.TestCase):
    """Run the native DINO scorer with synthetic logits, including the worker boundary."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prepare(Path(tmp.name))

    def prepare(self, root):
        self.root = root
        self.s2 = importlib.import_module('scripts.real_eval.2026-12-21_s2_grid')
        self.config = dict(schema='s2-grid-v1', class_ids=[42, 17, 57], linear_class_ids=[42],
                           connectivity=8, area_edges_px2=[8, 32], seam_width_px=1,
                           boundary_tolerance_px=1, path_tolerance_px=1)
        self.path = root / '2026-12-21-s2-grid.json'
        atomic_json(self.path, self.config)

    @contextmanager
    def workers(self, fixture):
        # Replace only initialization of the frozen model. Keep real adapter, crop decisions,
        # subprocess, tensor transport, timing, provenance and native cache.
        launch = s1.remote._worker_launch
        predict = s1.remote.SemanticPool.predict

        def command(config):
            exe, root, env, cmd = launch(config)
            if config['kind'] == s1.DINO and 's1_assets_sha256' in config:
                cmd = [str(exe), '-s', '-B', '-u', '-c', """
import importlib
from pathlib import Path
import torch
from scripts.real_eval import semantic_worker as worker
from scripts.real_eval.robustness_common import read_json
dino = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')

class Frozen(torch.nn.Module):
    def forward(self, inputs):
        red = inputs[:, 0]
        return torch.stack([red - .9, torch.ones_like(red)], dim=1)

def init(self, training_run, current_manifest, crop_size, crop_stride, **options):
    training = read_json(Path(training_run) / 'config.json')
    recipe = dino.saved_recipe(training)
    self.model, self.device, self.batch_size = Frozen().eval(), 'cpu', 2
    self.crop_size, self.crop_stride = crop_size, crop_stride
    self.metadata = dict(num_classes=2, categories=training['categories'],
                         head_checkpoint=dino.file_provenance(Path(training_run) / 'best.pth'),
                         architecture=recipe, backbone_provenance=dict(architecture=recipe),
                         category_to_channel=training['category_to_channel'],
                         checkpoint_origin_audit=dino._training_origin(training, current_manifest),
                         crop_size=crop_size, crop_stride=crop_stride)

dino.SemanticDINOScorer.__init__ = init
worker.main()
"""]
            return exe, root, env, cmd

        with patch.object(s1.remote, '_worker_launch', command), \
                patch.object(fixture, 'predict', predict):
            yield

    def _late_evidence(self, owner, *, external=False):
        case = BatchComparisonTests()
        case.prepare_batch(self.root)
        opts = [*case.options, '--s2-grid', str(self.path)]
        original = s1._frame_result
        paths = []

        def read_frame(folder, child, *args):
            if paths:
                path = paths[0]
                if external:
                    record = read_json(path)
                    record['metadata']['changed'] = True
                    atomic_json(path, record)
                else:
                    with np.load(path, allow_pickle=False) as source:
                        arrays = dict(source)
                    if owner:
                        arrays['scores'][0] = 0
                        arrays['predictions'][0] = False
                    else:
                        arrays['support'][:] = False
                    np.savez_compressed(path, **arrays)
                paths.append(sha256(path))
            entry, rows = original(folder, child, *args)
            if not paths:
                self.assertEqual(entry['image_id'], 7)
                self.assertEqual(entry['reused'], external)
                key = (entry['methods'][owner]['cache_key'] if owner
                       else entry['input_cache_key'])
                relative = f'records/{key}.json' if external else f'objects/{key}.npz'
                paths.append(folder / 'cache' / relative)
            return entry, rows

        parent = 'parent' if external else None
        with self.workers(case.fixture):
            if parent:
                case.invoke(parent, options=opts)
            with patch.object(s1, '_frame_result', read_frame):
                batch = case.invoke('late', options=opts, resume=parent, code=1)
            path, changed = paths
            self.assertEqual(sha256(path), changed)
            failed, healthy = batch['frames']
            keep = set(s1.BATCH_METHODS) - {owner} if owner else set()
            self.assertEqual((batch['status'], batch['comparison_complete'], batch['records']),
                             ('incomplete', False, len(keep) + 6))
            self.assertEqual((failed['status'], failed['exit_code'], failed['records']),
                             ('failed', 1, len(keep)))
            self.assertEqual((healthy['status'], healthy['records']), ('completed', 6))
            self.assertEqual(healthy['s2']['shift']['status'], 'completed')
            issue, = batch['s2']['errors']
            self.assertEqual((issue['image_id'], issue['segmenter']), (7, owner or 'shared input'))
            self.assertIn(path.name, issue['reason'])
            if owner:
                self.assertIn(path.name, case.assert_rejected_method(batch, 7, owner))
            self.assertEqual({r['segmenter'] for r in failed['s2']['classes']}, keep)
            self.assertEqual(failed['s2']['shift']['status'],
                             'completed' if s1.DINO in keep else 'failed')
            for summary in (batch, batch['s2']):
                self.assertEqual({r['segmenter'] for r in summary['per_building']
                                  if r['building_id'] == 'b'}, keep)
            self.assertEqual({r['segmenter'] for r in batch['classes'] if r['image_id'] == 7},
                             keep)
            self.assertTrue(all({r['left'], r['right']} <= keep
                                for r in batch['paired_by_building'] if r['building_id'] == 'b'))
            previous = [self.root / 'late']
            if parent:
                previous.append(self.root / parent)
            before = [case.file_hashes(p) for p in previous]
            retry = case.invoke('retry', options=opts, resume='late')
            self.assertEqual((retry['records'], retry['comparison_complete']), (12, True))
            self.assertEqual([f['reused'] for f in retry['frames']], [False, True])
            self.assertEqual(before, [case.file_hashes(p) for p in previous])

    def test_late_control_archive(self):
        self._late_evidence(s1.DINO)

    def test_late_shared_input(self):
        self._late_evidence(None)

    def test_late_external_marker(self):
        self._late_evidence('sam3', external=True)

    def _shared_case(self):
        from PIL import Image

        case = BatchComparisonTests()
        case.prepare_batch(self.root)
        opts = [*case.options, '--s2-grid', str(self.path)]
        with Image.open(self.root / 'frame.png') as source:
            pixels = np.array(source)
        pixels[0, 0, 3] = 255
        Image.fromarray(pixels).save(self.root / 'second.png')
        case.images[1].update(sha256=sha256(self.root / 'second.png'),
                              building_id=case.images[0]['building_id'])
        case.write_images()
        self.assertNotEqual(*[item['sha256'] for item in case.images])
        return case, opts

    def test_shared_shift_resume(self):
        case, opts = self._shared_case()
        with self.workers(case.fixture):
            clean = case.invoke('clean', options=opts)
        before = case.file_hashes(self.root / 'clean')
        with patch.object(s1, '_native_prediction', side_effect=AssertionError) as native, \
                patch.object(routes.SemanticPool, '_infer', side_effect=AssertionError) as infer, \
                patch.object(s1.visual, 'copy_native', wraps=s1.visual.copy_native) as transfer:
            again = case.invoke('again', options=opts, resume='clean')
        self.assertEqual((native.call_count, infer.call_count, transfer.call_count), (0, 0, 1))
        self.assertEqual(before, case.file_hashes(self.root / 'clean'))
        self.assertEqual(again['counts']['reused'], 2)
        self.assertTrue(all(f['s2']['shift']['reused'] for f in again['frames']))
        for name, batch in [('clean', clean), ('again', again)]:
            self.assertTrue(batch['comparison_complete'])
            self._check_shared_rows(name, batch, {7: (24, 20, 8), 2: (22, 19, 7)},
                                    resumed=name == 'again')

    def _change_mask(self):
        path = self.root / 'valid.npy'
        valid = np.load(path)
        self.assertTrue(valid[0, 1])
        valid[0, 1] = False
        np.save(path, valid)

    def _check_shared_rows(self, name, batch, expected, *, resumed):
        self.assertEqual((batch['records'], batch['s2']['errors']), (12, []))
        frames = batch['frames']
        self.assertEqual(len({f['rgb_sha256'] for f in frames}), 1)
        self.assertEqual(len({f['s2']['evaluation_key'] for f in frames}), 2)
        self.assertEqual(len({f['s2']['shift']['support_sha256'] for f in frames}), 2)
        cache = self.root / name / 'cache'
        archive, = (cache / 'objects').iterdir()
        marker, = (cache / 'records').iterdir()
        self.assertEqual(marker.stem, archive.stem)
        for index, frame in enumerate(frames):
            shift = frame['s2']['shift']
            self.assertEqual(shift['status'], 'completed')
            self.assertEqual(shift['reused'], resumed or index == 1)
            self.assertEqual(shift['cache_key'], marker.stem)
            self.assertEqual(shift['control_key'], frame['methods'][s1.DINO]['cache_key'])
            self.assertEqual(shift['marker_sha256'], digest(read_json(marker)))
            self.assertEqual(shift['artifact_sha256'], sha256(archive))
            row, = [r for r in frame['s2']['classes'] if r['class_id'] == 42
                    and r['grid'] == 'shifted']
            self.assertEqual((row['scores']['valid_pixels'], row['change']['near']['support'],
                              row['change']['far']['support']), expected[frame['image_id']])
        pooled, = [r for r in batch['s2']['per_building'] if r['class_id'] == 42
                   and r['grid'] == 'shifted']
        self.assertEqual((pooled['frames'], pooled['seam_frames']), (2, 2))
        return pooled

    def test_shared_shift_mask_retry(self):
        case, opts = self._shared_case()
        orders = {'first': ('2', '7'), 'last': ('7', '2')}
        expected = {2: (21, 18, 7), 7: (24, 20, 8)}
        with self.workers(case.fixture):
            for name, ids in orders.items():
                case.invoke(name, ids, options=opts)
            saved = {name: case.file_hashes(self.root / name) for name in orders}
            self._change_mask()
            fresh = case.invoke('fresh', orders['first'], options=opts)
            reference = self._check_shared_rows('fresh', fresh, expected, resumed=False)
            self.assertEqual((reference['near']['comparable'], reference['far']['comparable']),
                             (38, 15))
            self.assertEqual([reference['counts'][k] for k in ('tp', 'fp', 'fn')], [2, 4, 2])
            self.assertEqual(reference['metrics']['f1'], .4)
            for parent, ids in orders.items():
                name = parent + '-retry'
                with self.subTest(order=ids):
                    with patch.object(s1, '_native_prediction',
                                      wraps=s1._native_prediction) as native:
                        retry = case.invoke(name, ids, options=opts, resume=parent)
                    self.assertTrue(retry['comparison_complete'])
                    self.assertEqual({f['image_id']: f['reused'] for f in retry['frames']},
                                     {2: False, 7: True})
                    self.assertFalse(any('s2_offset' in call.args[1]['preflight']['config']
                                         for call in native.call_args_list))
                    pooled = self._check_shared_rows(name, retry, expected, resumed=True)
                    self.assertEqual(pooled, reference)
                    before = case.file_hashes(self.root / name)
                    same = name + '-same'
                    with patch.object(s1, '_native_prediction') as native, \
                            patch.object(routes.SemanticPool, '_infer') as infer:
                        replay = case.invoke(same, ids, options=opts, resume=name)
                    native.assert_not_called()
                    infer.assert_not_called()
                    self.assertEqual(replay['counts']['reused'], 2)
                    run = read_json(self.root / same / 'run.json')
                    self.assertFalse(run['inference_performed'])
                    again = self._check_shared_rows(same, replay, expected, resumed=True)
                    self.assertEqual(again, reference)
                    self.assertEqual(before, case.file_hashes(self.root / name))
            self.assertEqual(saved, {name: case.file_hashes(self.root / name) for name in orders})

    def test_shared_shift_after_first_failure(self):
        case, opts = self._shared_case()
        predict = s1._native_prediction
        attempts = []

        def fail_once(pool, check, *args, **kwargs):
            if 's2_offset' in check['preflight']['config']:
                attempts.append(True)
                if len(attempts) == 1:
                    raise RuntimeError('first shift failed')
            return predict(pool, check, *args, **kwargs)

        with self.workers(case.fixture), patch.object(s1, '_native_prediction', fail_once):
            first = case.invoke('first', options=opts, code=1)
            self.assertEqual([f['s2']['shift']['status'] for f in first['frames']],
                             ['failed', 'completed'])
            self.assertEqual(first['records'], 12)
            before = case.file_hashes(self.root / 'first')
            retry = case.invoke('retry', options=opts, resume='first')
        self.assertEqual(len(attempts), 2)
        self.assertEqual(before, case.file_hashes(self.root / 'first'))
        self.assertEqual(retry['counts']['reused'], 2)
        self.assertFalse(read_json(self.root / 'retry/run.json')['inference_performed'])
        self._check_shared_rows('retry', retry, {7: (24, 20, 8), 2: (22, 19, 7)}, resumed=True)

    def test_shared_shift_unknown_first(self):
        case, opts = self._shared_case()
        coco = case.fixture.coco
        coco['annotations'] = [a for a in coco['annotations'] if a['image_id'] != 7]
        atomic_json(self.root / 'coco.json', coco)
        with self.workers(case.fixture):
            first = case.invoke('first', options=opts, code=2)
            before = case.file_hashes(self.root / 'first')
            retry = case.invoke('retry', options=opts, resume='first', code=2)
        self.assertEqual(before, case.file_hashes(self.root / 'first'))
        for name, batch in [('first', first), ('retry', retry)]:
            self.assertFalse(batch['comparison_complete'])
            pooled = self._check_shared_rows(name, batch, {7: (0, 20, 8), 2: (22, 19, 7)},
                                             resumed=name == 'retry')
            self.assertEqual(pooled['supervised_frames'], 1)

    def test_shared_shift_damaged_parent_on_mask_retry(self):
        case, opts = self._shared_case()
        ids = ('2', '7')
        with self.workers(case.fixture):
            case.invoke('first', ids, options=opts)
            self._change_mask()
            marker, = (self.root / 'first/cache/records').iterdir()
            record = read_json(marker)
            record['metadata']['changed'] = True
            atomic_json(marker, record)
            before = case.file_hashes(self.root / 'first')
            retry = case.invoke('retry', ids, options=opts, resume='first', code=1)
        self.assertEqual(before, case.file_hashes(self.root / 'first'))
        self.assertEqual((retry['records'], retry['comparison_complete']), (12, False))
        self.assertTrue(retry['s2']['errors'])
        for frame in retry['frames']:
            self.assertEqual(frame['records'], 6)
            self.assertEqual(frame['s2']['shift']['status'], 'failed')
            self.assertEqual({r['segmenter'] for r in frame['s2']['classes']},
                             set(s1.BATCH_METHODS))
            self.assertFalse(any('change' in r for r in frame['s2']['classes']))

    def test_grid_stitch_and_phase(self):
        import torch

        scorer = self.s2.dino.SemanticDINOScorer
        worker = scorer.__new__(scorer)
        worker.crop_size, worker.crop_stride = 5, 4
        worker.metadata = dict(num_classes=1)
        worker.device, worker.batch_size = 'cpu', 2
        rgb = np.arange(3 * 12 * 3, dtype=np.uint8).reshape(3, 12, 3)

        def run(offset):
            audit = {}
            mask = worker._probabilities(rgb, offset=offset, audit=audit)[0] >= .5
            return mask, audit['owners']

        worker.model = lambda x: x[:, :1] - .2
        first, zero = run(0)
        again, same = run(0)
        moved, shift = run(2)
        np.testing.assert_array_equal(first, rgb[..., 0] >= 51)
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(zero, same)
        np.testing.assert_array_equal(first, moved)
        np.testing.assert_array_equal(zero, [[0] * 4 + [1] * 4 + [2] * 4] * 3)
        np.testing.assert_array_equal(shift, [[0] * 2 + [1] * 4 + [2] * 3 + [3] * 3] * 3)
        valid = np.ones_like(first)
        m = self.s2.metrics
        for target, owners in ((again, same), (moved, shift)):
            band = m.seam_band(zero, owners, 1)
            result = m.disagreement(first, target, valid, band, valid)
            self.assertEqual((result['near']['rate'], result['far']['rate']), (0., 0.))

        def edge(inputs):
            logits = -torch.ones_like(inputs[:, :1])
            logits[:, :, :, 1] = 1
            return logits

        worker.model = edge
        first, zero = run(0)
        moved, shift = run(2)
        # The last zero window starts at 7, yet owns only columns 8..11.
        self.assertEqual(np.flatnonzero(first[0]).tolist(), [1, 5, 8])
        self.assertEqual(np.flatnonzero(moved[0]).tolist(), [3, 7])
        band = m.seam_band(zero, shift, 1)
        result = m.disagreement(first, moved, valid, band, valid)
        for key, pair in (('near', (15, 27)), ('far', (0, 9))):
            self.assertEqual((result[key]['changed'], result[key]['comparable']), pair)
        self.assertEqual(result['near_minus_far'], 15 / 27)
        cover = valid.copy()
        cover[0, 1] = False
        lost = m.disagreement(first, moved, valid, band, cover)
        self.assertEqual((lost['near']['changed'], lost['near']['lost']), (14, 1))
        empty = m.disagreement(first, moved, valid, valid, valid)
        self.assertIsNone(empty['near_minus_far'])
        self.assertIsNone(empty['far']['rate'])

    def test_control_resume_rescore_and_stale_shift(self):
        case = BatchComparisonTests()
        case.prepare_batch(self.root)
        opts = [*case.options, '--s2-grid', str(self.path)]
        with self.workers(case.fixture):
            original = case.invoke('original', ['2'])
            batch = case.invoke('diagnostic', ['2'], options=opts)
        before, frame = original['frames'][0], batch['frames'][0]
        self.assertEqual(batch['records'], 6)
        self.assertEqual(batch['classes'], original['classes'])
        for name in s1.BATCH_METHODS:
            for field in ('cache_key', 'artifact_sha256', 'proposals_sha256'):
                self.assertEqual(before['methods'][name].get(field),
                                 frame['methods'][name].get(field))
        diag = frame['s2']
        shift = diag['shift']
        self.assertEqual(shift['shifted']['offset'], 1)
        self.assertEqual(shift['shifted']['padding_ltrb'], [2, 0, 0, 0])
        self.assertEqual(shift['status'], 'completed')
        self.assertNotEqual(shift['cache_key'], shift['control_key'])
        for name in (s1.GLA, 'lposs_stock', 'sam3', s1.YOLOE_REFINED, s1.REFINED):
            self.assertEqual(diag['methods'][name]['status'], 'not_applicable')
            self.assertTrue(diag['methods'][name]['reason'])
        changed = [r['change'] for r in diag['classes'] if 'change' in r]
        self.assertEqual(len(changed), 2)
        for change in changed:
            self.assertEqual(change['near']['changed'] + change['far']['changed'], 0)
            self.assertEqual(change['near']['comparable'] + change['far']['comparable'], 26)
        self.assertTrue(batch['s2']['macro_by_building'])
        saved = case.file_hashes(self.root / 'diagnostic')
        with patch.object(routes.SemanticPool, '_infer', side_effect=AssertionError), \
                patch.object(s1, '_native_prediction', side_effect=AssertionError):
            same = case.invoke('same', ['2'], options=opts, resume='diagnostic')
            self.assertEqual(same['counts']['reused'], 1)
            self.assertTrue(same['frames'][0]['s2']['shift']['reused'])
            self.assertEqual(same['frames'][0]['s2']['classes'], diag['classes'])
            atomic_json(self.path, dict(self.config, boundary_tolerance_px=0))
            scored = case.invoke('tolerance', ['2'], options=opts, resume='same')
            self.assertNotEqual(scored['frames'][0]['s2']['evaluation_key'],
                                diag['evaluation_key'])
            case.fixture.coco['annotations'].pop(2)
            atomic_json(self.root / 'coco.json', case.fixture.coco)
            labeled = case.invoke('labels', ['2'], options=opts, resume='tolerance')
        new = labeled['frames'][0]
        self.assertFalse(read_json(self.root / 'labels/run.json')['inference_performed'])
        self.assertNotEqual(scored['frames'][0]['s2']['evaluation_key'],
                            new['s2']['evaluation_key'])
        self.assertNotEqual(diag['classes'], new['s2']['classes'])
        self.assertEqual([r['change'] for r in new['s2']['classes'] if 'change' in r], changed)
        for name in s1.BATCH_METHODS:
            self.assertEqual(new['methods'][name]['artifact_sha256'],
                             frame['methods'][name]['artifact_sha256'])
        self.assertEqual(new['s2']['shift']['artifact_sha256'], shift['artifact_sha256'])
        with patch.object(s1, '_native_prediction', side_effect=AssertionError):
            coco = self.root / 'coco.json'
            atomic_json(coco, dict(case.fixture.coco, annotations=[]))
            unknown = case.invoke('unknown', ['2'], options=opts, resume='labels', code=2)
            rows = unknown['frames'][0]['s2']['classes']
            self.assertFalse(any(r['scores'].get('valid_pixels') for r in rows))
            self.assertEqual([r['change'] for r in rows if 'change' in r], changed)
            atomic_json(coco, case.fixture.coco)
            back = case.invoke('known', ['2'], options=opts, resume='unknown')
            self.assertEqual(back['frames'][0]['s2']['classes'], new['s2']['classes'])
        self.assertEqual(saved, case.file_hashes(self.root / 'diagnostic'))
        path = self.root / 'labels/cache/objects' / (shift['cache_key'] + '.npz')
        path.write_bytes(b'corrupt')
        stale = case.invoke('stale', ['2'], options=opts, resume='labels', code=1)
        self.assertEqual(stale['records'], 6)
        self.assertEqual(stale['frames'][0]['s2']['shift']['status'], 'failed')
        self.assertFalse(any('change' in r for r in stale['frames'][0]['s2']['classes']))

    def test_region_boundary_empty_and_unknown(self):
        m = self.s2.metrics
        target = np.zeros((5, 11), bool)
        target[2, 2:9] = True
        valid = np.ones_like(target)
        missing = target.copy()
        missing[2, 5] = False
        empty = np.zeros_like(valid)

        def score(gt, pred, known):
            labels = np.where(known, gt, 255).astype(np.uint8)
            row = dict(class_id=42, status='evaluated' if known.any() else 'no_evaluable_pixels',
                       **m.binary.evaluate_mask(pred, labels))
            return m.supervised(row, gt, pred, known, pred, self.config)

        row = score(target, missing, valid)
        self.assertEqual([row[k] for k in ('tp', 'fp', 'fn', 'recall', 'iou', 'f1')],
                         [6, 0, 1, 6/7, 6/7, 12/13])
        self.assertEqual(row['valid_pixels'], 55)
        self.assertEqual(row['lost_known'], 49)
        small = row['area_bins'][0]
        self.assertEqual((small['regions'], small['region_recall'], small['pixel_recall']),
                         (1, 1, 6/7))
        self.assertEqual(row['endpoint_connectivity']['fraction'], 0.)
        exact = score(target, target, valid)
        self.assertEqual(exact['native_boundary']['f1'], 1.)
        self.assertEqual(exact['endpoint_connectivity']['fraction'], 1.)
        missed = score(target, empty, valid)
        self.assertTrue(missed['empty_prediction'])
        self.assertEqual((missed['fn'], missed['native_boundary']['f1']), (7, 0.))
        negative = score(empty, empty, valid)
        self.assertTrue(negative['absent_gt'])
        self.assertIsNone(negative['f1'])
        self.assertEqual(negative['fpr'], 0.)
        unknown = score(target, target, empty)
        self.assertEqual((unknown['valid_pixels'], unknown['status']), (0, 'no_evaluable_pixels'))
        self.assertIsNone(unknown['f1'])
        self.assertIsNone(m.boundary(target, target, target, 1)['f1'])
        border = score(target, target, target)
        self.assertEqual(border['area_bins'][0]['truncated'], 1)
        self.assertEqual(border['endpoint_connectivity']['paths'], 0)
        self.assertIsNotNone(border['endpoint_connectivity']['reason'])
        thick = target.copy()
        thick[1, 2:9] = True
        self.assertIsNone(score(thick, thick, valid)['endpoint_connectivity']['fraction'])

        def frame(building, result):
            item = dict(segmenter='fixture', class_id=42, grid='control', scores=result)
            return dict(building_id=building, s2=dict(classes=[item]))

        grouped = m.aggregate([frame('a', exact), frame('a', exact), frame('b', missed),
                               frame('b', unknown), frame(None, exact)])
        macro, = grouped['macro_by_building']
        self.assertEqual(macro['metrics']['f1'], dict(mean=.5, contributors=2))
        self.assertEqual(grouped['per_building'][0]['supervised_frames'], 2)

    def test_visual_controls_survive_shift_failure(self):
        case = VisualSupportTests()
        case.prepare(self.root)
        case.options.extend(['--s2-grid', str(self.path)])
        original = s1._native_prediction

        def fail_shift(pool, check, *args, **kwargs):
            if 's2_offset' in check['preflight']['config']:
                raise RuntimeError('failed shift only')
            return original(pool, check, *args, **kwargs)

        with self.workers(case.case.fixture):
            with patch.object(s1, '_native_prediction', fail_shift):
                failed = case.invoke('failed', ids=['2'], code=1)
            retry = case.invoke('retry', ids=['2'], resume='failed')
        self.assertEqual((failed['records'], failed['visual_comparison']['exact_frame_classes']),
                         (8, 1))
        self.assertEqual(failed['frames'][0]['s2']['shift']['status'], 'failed')
        self.assertEqual(retry['counts']['reused'], 1)
        self.assertFalse(retry['visual_comparison']['support_forwards'])
        diag = retry['frames'][0]['s2']
        self.assertEqual(diag['shift']['status'], 'completed')
        for name in (case.one, case.five):
            self.assertEqual(diag['methods'][name]['status'], 'not_applicable')
            row, = [r for r in diag['classes'] if r['segmenter'] == name and r['class_id'] == 42]
            self.assertEqual(row['scores']['fn_inside_boxes'] + row['scores']['fn_outside_boxes'],
                             row['scores']['fn'])
            self.assertIn('native_boundary', row['scores'])
            self.assertNotIn('boundary_f1', row['scores'])

    def test_config_and_single_window(self):
        for field, value in (('schema', 'unknown'), ('class_ids', [3]),
                             ('linear_class_ids', [11]), ('area_edges_px2', [8, 4]),
                             ('connectivity', True), ('seam_width_px', 0),
                             ('path_tolerance_px', -1), ('offset', 8)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.s2.validate(dict(self.config, **{field: value}),
                                 [dict(id=i) for i in self.config['class_ids']])
        grid = dict(crop_size=5, crop_stride=3)
        initial, zero = self.s2.layout((4, 4), grid, 0, 'rgb')
        shifted, moved = self.s2.layout((4, 4), grid, 1, 'rgb')
        self.assertEqual(initial['windows_xywh'], shifted['windows_xywh'])
        np.testing.assert_array_equal(zero, moved)
        self.assertFalse(self.s2.metrics.seam_band(zero, moved, 1).any())
        large = dict(crop_size=512, crop_stride=448)
        plan, owners = self.s2.layout((1043, 1425), large, 224, 'rgb')
        self.assertEqual(plan['padding_ltrb'], [224, 224, 0, 0])
        self.assertEqual(plan['windows_xywh'][-1], [913, 531, 512, 512])
        self.assertEqual((owners >= 0).sum(), 1043 * 1425)


def _rns_masks(image):
    height, width = image.shape[:2]
    # Two tiny proposals vanish, two others overlap. The lower band stays unassigned.
    red = image[3 * height // 8, 9 * width // 14, 0]
    cut = width // 2 + int(round(float(red) * 255)) % 7
    masks = np.zeros((4, height, width), bool)
    masks[0, :height // 2, :cut] = True
    masks[1, :2, :2] = True
    masks[2, :3 * height // 4, cut - 3:] = True
    masks[3, :2, -2:] = True
    return [dict(segmentation=mask, area=int(mask.sum())) for mask in masks]


def _rns_dependencies(torch, mode):
    """Identical external substitutes in two fresh interpreters. Keep backward and AdamW."""
    from types import ModuleType
    import yaml

    # Initialize torch's lazy optimizer imports before substituting optional packages.
    import torch._dynamo

    def stub(name, **values):
        module = ModuleType(name)
        vars(module).update(values)
        sys.modules[name] = module
        return module

    class Config(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

        @staticmethod
        def load(path):
            return json.loads(json.dumps(yaml.safe_load(Path(path).read_text())),
                              object_hook=Config)

        @staticmethod
        def to_container(cfg, resolve):
            return json.loads(json.dumps(cfg))

    # Only import-time dependencies for the dataset/config path unused by façade inputs.
    stub('hydra', compose=None, initialize=None)
    stub('omegaconf', OmegaConf=Config)
    stub('addict', Dict=dict)
    stub('prettytable', PrettyTable=None)
    stub('yapf.yapflib.yapf_api', FormatCode=None)
    transforms = stub('torchvision.transforms', Normalize=lambda *args: torch.nn.Identity())
    stub('torchvision', transforms=transforms)

    class Generator:
        def __init__(self, model, **settings):
            assert settings == dict(points_per_side=32, points_per_batch=512,
                                    pred_iou_thresh=.4, stability_score_thresh=.4,
                                    multimask_output=False)

        def _process_batch(self, points):
            assert len(points) == 512

        def generate(self, image):
            assert image.dtype == np.float32 and 0 <= image.min() <= image.max() <= 1
            h, w = image.shape[:2]
            grid = np.array([((x + .5) * w / 32, (y + .5) * h / 32)
                             for y in range(32) for x in range(32)])
            self._process_batch(grid[:512])
            self._process_batch(grid[512:])
            return [] if mode == 'pinned-empty' else _rns_masks(image)

    def build_sam2(config, weights, *, device, apply_postprocessing):
        assert config.endswith('sam2.1_hiera_l.yaml') and device == 'cuda'
        assert weights.endswith('sam2.1_hiera_large.pt') and not apply_postprocessing
        return object()

    stub('sam2')
    stub('sam2.build_sam', build_sam2=build_sam2)
    stub('sam2.automatic_mask_generator', SAM2AutomaticMaskGenerator=Generator)

    class Interactive(torch.nn.Module):
        inst_interactive_predictor = True

        def predict_inst(self, state, *, point_coords, point_labels, multimask_output,
                         return_logits, normalize_coords):
            assert not multimask_output and return_logits and normalize_coords
            assert point_coords.shape == (32, 1, 2) and point_labels.shape == (32, 1)
            assert np.all(point_labels == 1)
            image = state['image']
            logits = np.full((32, 1, *image.shape[:2]), -3., np.float32)
            scores = np.zeros((32, 1), np.float32)
            if point_coords[0, 0, 1] == image.shape[0] / 64:
                for i, row in enumerate(_rns_masks(image)):
                    logits[i, 0, row['segmentation']] = 3
                    scores[i] = .9 - .1 * i
            return logits, scores, None

    def build_sam3_image_model(**kwargs):
        assert kwargs == dict(bpe_path='bpe.gz', checkpoint_path='sam3.pt',
                              enable_inst_interactivity=True, load_from_HF=False,
                              device='cuda', eval_mode=True)
        torch.rand(100)  # Must not alter the subsequent classifier initialization.
        model = Interactive()
        builder._load_checkpoint(model, kwargs['checkpoint_path'])
        return model

    class Processor:
        def __init__(self, model, device):
            assert device == 'cuda'

        def set_image(self, image):
            assert image.mode == 'RGB' and np.asarray(image).dtype == np.uint8
            return dict(image=np.asarray(image) / np.float32(255))

    builder = stub('sam3.model_builder', build_sam3_image_model=build_sam3_image_model,
                   _load_checkpoint=lambda model, path: model.load_state_dict({}))
    stub('sam3.model.sam3_image_processor', Sam3Processor=Processor)
    stub('sam3.model.sam3_image', Sam3Image=Interactive)
    stub('torchvision.ops', nms=lambda boxes, scores, threshold: torch.argsort(-scores))

    class OpenClip(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = SimpleNamespace(
                proj=torch.eye(768, 512), positional_embedding=torch.ones(197, 768),
                transformer=SimpleNamespace(resblocks=[torch.nn.Identity()] * 2))

        def encode_text(self, tokens):
            return (torch.arange(512)[None] + tokens).remainder(11).float() + 1

    def weights(name, pretrained):
        assert name == 'ViT-B-16'
        if pretrained != 'laion2b_s34b_b88k':
            assert Path(pretrained).read_bytes() == b'fixture only'
        return OpenClip(), None

    stub('open_clip', get_tokenizer=lambda name: lambda text: torch.tensor([[len(text)]]),
         create_model_from_pretrained=weights)

    class Index:
        def __init__(self, resources, dim):
            assert dim == 512

        def add(self, values):
            assert values.shape == (6, 512)
            self.rows = torch.where(torch.isfinite(values).all(1))[0]
            self.bank = values[self.rows]

        def search(self, query, k):
            assert k == 4
            scores, indices = torch.topk(query @ self.bank.T, k)
            return scores, self.rows[indices]

    stub('faiss', StandardGpuResources=object, GpuIndexFlatIP=Index,
         contrib=stub('faiss.contrib', torch_utils=stub('faiss.contrib.torch_utils')))
    original_to = torch.Tensor.to

    def to(tensor, *args, **kwargs):
        if args and str(args[0]) == 'cuda':
            args = ('cpu', *args[1:])
        return original_to(tensor, *args, **kwargs)

    torch.Tensor.to = to
    torch.Tensor.cuda = lambda tensor, *args, **kwargs: tensor
    torch.cuda.synchronize = lambda: None
    return Config


def _observe_rns(api, torch, path):
    """Read the tensors at the authors' call sites on each side of the comparison."""
    observed = {}
    fits = []

    def features(model, rgb):
        # Nonconstant patch features make transposes, padding and pooling observable.
        pooled = torch.nn.functional.avg_pool2d(rgb, 16)
        return pooled.repeat(1, 256, 1, 1) + .05, None

    api.mask.MaskClip.extract_feat = features
    calls = set()
    required = {api.main.create_support_set, api.main.set_class_embeddings,
                api.main.gt_mask_pooling, api.test.slide_inference, api.test.inference,
                api.clip.CLIP_OVSS.forward, api.mask.MaskClip.forward,
                api.core.RNS_Inference, api.core.retrieve_similar_feats,
                api.linear.linear_layer.forward}
    watch = {f.__code__ for f in required}

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code in watch:
            calls.add(frame.f_code)
        if event == 'call' and frame.f_code is api.linear.linear_layer.forward.__code__:
            layer, inputs = frame.f_locals['self'], frame.f_locals['X']
            fits.append(layer.training)
            if len(fits) == 1 or not layer.training:
                key = 'fit' if layer.training else 'predict'
                observed[key] = inputs.detach().numpy().copy()
                observed[key + '_weights'] = layer.output_layer.detach().numpy().copy()
        if event == 'return' and frame.f_code is api.core.retrieve_similar_feats.__code__:
            observed['neighbors'] = arg[1].numpy()
            observed['queries'] = frame.f_locals['query_feats'].numpy()
        if event == 'call' and frame.f_code is api.core.propose_masks.__code__:
            observed['patches'] = frame.f_locals['vlm_features'].numpy()
        if event == 'return' and frame.f_code is api.core.propose_masks.__code__ and arg:
            observed['regions'] = arg[1].numpy()
        if event == 'call' and frame.f_code is api.clip.CLIP_OVSS.forward.__code__:
            observed.setdefault('patches', frame.f_locals['vlm_features'].numpy())

    inference = api.test.inference

    def observe(*args, **kwargs):
        try:
            result = inference(*args, **kwargs)
        finally:
            sys.setprofile(None)
        assert calls == watch, [code.co_name for code in watch - calls]
        model = args[0]
        assert not any(p.requires_grad for p in model.parameters())
        assert model.class_names == ['other surface', 'wall defect', 'element']
        assert fits == [True] * 700 + [False]
        assert not np.array_equal(observed['fit_weights'], observed['predict_weights'])
        np.savez(path, **observed, calls=fits, selected=model.support_images.img_infos,
                 bank=model.support_vlm_feats.numpy(), scores=result[0].detach().numpy(),
                 argmax=result[0].argmax(0).numpy(), image=args[1].numpy())
        return result

    api.test.inference = observe
    sys.setprofile(profile)


def _rns_pinned(bridge, root, torch, path, options, mode):
    config = _rns_dependencies(torch, mode)
    api, _ = bridge._imports(root, bridge._checkout(root))
    api.cfg = config.load('configs/clip.yaml')
    api.torch = torch
    variant = options.get('variant', 'patch')
    if variant != 'patch':
        api.builder = sys.modules['sam2.build_sam']
        api.builder.compose = lambda config_name: config.load(root / 'sam2' / config_name)
        package = 'sam2' if variant == 'sam21' else 'sam3'
        sources = {package: dict(root=str(root), files=[])}
        bridge._proposal_api(api, options, dict(sources=sources))
    _observe_rns(api, torch, path)
    return api


def _direct_rns(folder, variant, mode):
    """Independent author entry points, raw arrays and transforms, no bridge or worker."""
    import random
    import torch

    root = Path(os.environ['RNS_CONTRACT_ROOT']).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    config = _rns_dependencies(torch, mode)
    import main_eval
    from core import rns
    from core.TTA_models import Linear
    from datasets.transforms.transforms import ImageToTensorV2
    from mmseg_utils.apis import test
    from mmseg_utils.datasets.pipelines.transforms import Resize
    from models.clip_ovss import clip_ovss
    from models.maskclip import maskclip

    cfg = config.load('configs/clip.yaml')
    mask = config.load('configs/maskclip.yaml').model
    assert mask.clip_model == 'ViT-B-16' and mask.decode_head.pretrained == 'laion2b_s34b_b88k'
    assert cfg.model.backbones == ['CLIP'] and cfg.method.mask_proposal_strategy == 'None'
    assert cfg.method.use_text and cfg.method.epochs == 700
    assert (cfg.support.images_per_class, cfg.support.support_seed, cfg.support.k) == (1, 100, 4)
    if variant != 'patch':
        cfg.model.backbones = ['CLIP', 'SAM']
        cfg.method.mask_proposal_strategy = 'SAM'
    api = SimpleNamespace(main=main_eval, core=rns, linear=Linear, test=test,
                          clip=clip_ovss, mask=maskclip)
    _observe_rns(api, torch, folder / 'direct.npz')
    raw = np.load(folder / 'raw.npz', allow_pickle=False)

    class Train:
        reduce_zero_label = False
        img_infos = [0, 1, 2]
        CLASSES = ['other surface', 'wall defect', 'element']

        def __len__(self):
            return len(self.img_infos)

        def __getitem__(self, index):
            slot = self.img_infos[index]
            sample = dict(img=raw[f'rgb_{slot}'], gt_semantic_seg=raw[f'labels_{slot}'],
                          scale=(2048, 448), seg_fields=['gt_semantic_seg'])
            loaded = ImageToTensorV2(['img'])(Resize(keep_ratio=True)(sample))
            meta = SimpleNamespace(data={'img_info': {'filename': str(slot)}})
            return dict(img=[loaded['img']], gt_semantic_seg=[loaded['gt_semantic_seg']],
                        img_metas=[meta])

    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    main_eval.build_seg_dataset = lambda *args, **kwargs: Train()
    model = main_eval.build_model(cfg.model, class_names=Train.CLASSES, dataset_key='facade')
    model.device = 'cuda'
    model.apply_found = False
    model.cuda().eval().requires_grad_(False)
    main_eval.create_support_set(cfg, 'facade', model)
    rgb = raw['target']
    resized = Resize(keep_ratio=True)(dict(img=rgb, scale=(2048, 448), seg_fields=[]))
    image = ImageToTensorV2(['img'])(resized)['img'][None]
    meta = SimpleNamespace(data=[[dict(img_shape=resized['img_shape'], ori_shape=rgb.shape)]])
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        try:
            test.inference(model, image, meta, rescale=True)
        finally:
            os.chdir(folder)


def _rns_fixture():
    """External API spies for the worker process. No weights, optimizer or GPU."""
    from scripts.real_eval import semantic_worker

    bridge = importlib.import_module('scripts.real_eval.2026-12-21_rns_worker')

    def runtime(config, checked):
        assert set(config) <= s1.rns.RUNTIME | {'s1_measure', 's1_assets_sha256', 'support'}
        path = Path(config['source_root']) / 'fixture.txt'
        mode = path.read_text()
        checked['sources']['rns'] = dict(root=str(path.parent), files=[
            dict(path=path.name, sha256=sha256(path))])
        if mode == 'changed-pin':
            raise bridge.IntegrityError('wrong RNS revision')
        if '--preflight' in sys.argv:
            return None
        import torch
        torch.Tensor.cuda = lambda tensor: tensor
        torch.cuda.synchronize = lambda: None
        assert len(config['support']) == 3
        assert all(set(s) == {'rgb_sha256', 'map_sha256'} for s in config['support'])
        if mode.startswith('pinned'):
            return _rns_pinned(bridge, Path(os.environ['RNS_CONTRACT_ROOT']).resolve(), torch,
                               path.parent / 'worker.npz', config, mode)
        api = SimpleNamespace(torch=torch)
        api.cfg = SimpleNamespace(support=SimpleNamespace(scales=[[2048, 448]]),
                                  test=SimpleNamespace(scales=[[2048, 448]]), model='clip')
        calls = []

        def resize(sample):
            assert sample['scale'] == (2048, 448)
            for key in ['img', *sample['seg_fields']]:
                sample[key] = sample[key].repeat(4, axis=0).repeat(4, axis=1)
            if mode == 'vanish' and 'gt_semantic_seg' in sample:
                sample['gt_semantic_seg'].fill(255)
            return dict(sample, img_shape=sample['img'].shape)

        def tensor(sample):
            return dict(sample, img=torch.from_numpy(sample['img']).permute(2, 0, 1) / 255.)

        api.pipeline = SimpleNamespace(Resize=lambda keep_ratio: resize)
        api.transforms = SimpleNamespace(ImageToTensorV2=lambda keys: tensor)

        class MaskClip:
            pass

        class CLIP_OVSS(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.clip_backbone = MaskClip()
                self.encoder = torch.nn.Parameter(torch.ones(1))

            def cuda(self):
                return self

        def load(name, pretrained):
            assert name == 'ViT-B-16' and pretrained == config['clip_checkpoint']
            calls.append('local')

        def build_model(spec, class_names, dataset_key):
            assert spec == 'clip' and dataset_key == 'facade'
            assert class_names == ['other surface', 'wall defect', 'element']
            for _ in range(2):
                api.mask.create_model_from_pretrained('ViT-B-16', pretrained='laion2b_s34b_b88k')
            calls.append('CLIP_OVSS')
            return CLIP_OVSS()

        def create_support_set(cfg, dataset_key, model):
            assert not model.training and not model.encoder.requires_grad
            dataset = api.main.build_seg_dataset(None, scales=cfg.support.scales, split='support')
            assert dataset_key == 'facade' and dataset.reduce_zero_label is False
            assert dataset.img_infos == [0, 1, 2]
            assert len(dataset.CLASSES) == 3
            # Unapproved labels, overlaps and unknown pixels are not background.
            mask = dataset[0]['gt_semantic_seg'][0][::4, ::4]
            assert mask[1, 3] == mask[3, 6] == 255 and mask[0, 6] == 0
            assert mask[0, 1] == 2
            assert dataset[1]['gt_semantic_seg'][0][0, -1] == 1
            dataset.img_infos = [0, 1]
            model.labels_per_support_image = torch.tensor([[1, 0, 1], [0, 1, 1]]).bool()
            model.drop_classes = torch.empty(0)
            bank = torch.eye(6)
            bank[[1, 3]] = float('inf')
            model.support_vlm_feats = bank
            calls.append('create_support_set')

        api.clip = SimpleNamespace(CLIP_OVSS=CLIP_OVSS)
        api.mask = SimpleNamespace(create_model_from_pretrained=load, MaskClip=MaskClip)
        api.main = SimpleNamespace(build_seg_dataset=None, build_model=build_model,
                                   create_support_set=create_support_set)

        class Index:
            def __init__(self, resources, dim):
                assert dim == 6

            def add(self, bank):
                assert bank.size(0) == 6 and bank[1].isinf().all()

            def search(self, features, k):
                assert k == 4
                rows = torch.tensor([[4, 2, 5, 0]]).repeat(len(features), 1)
                if mode == 'empty':
                    rows = rows[:0]
                if mode in ('outside', 'absent', 'negative'):
                    rows[0, 0] = dict(outside=6, absent=1, negative=-1)[mode]
                calls.append('search')
                return torch.ones_like(rows).float(), rows

        class Classifier(torch.nn.Module):
            def forward(self, value):
                return value

        def classifier(**kwargs):
            calls.append('linear_layer')
            return Classifier()

        def inference(model, image, meta, *, rescale):
            assert rescale and not torch.is_inference_mode_enabled()
            record = meta.data[0][0]
            h, w, _ = record['ori_shape']
            assert record['img_shape'] == (4 * h, 4 * w, 3)
            assert tuple(image.shape) == (1, 3, 4 * h, 4 * w)
            calls.append('inference')
            if mode == 'one-fails' and int((image[0, 0, 4, 16] * 255).item()) == 160:
                raise RuntimeError('fixture query failure')
            faiss = api.core.faiss
            index = faiss.GpuIndexFlatIP(faiss.StandardGpuResources(), 6)
            index.add(model.support_vlm_feats)
            patches = ((h + 3) // 4) * ((w + 3) // 4)
            query = torch.ones(patches, 6)
            index.search(query, 4)
            layer = api.core.linear_layer()
            rows = [0, 2, 4, 5] if mode != 'fit' else [2, 0, 4, 5]
            values = torch.cat([model.support_vlm_feats[rows], torch.ones(18, 6)])
            for _ in range(700):
                layer(values)
            layer.eval()(query)
            assert calls == ['local', 'local', 'CLIP_OVSS', 'create_support_set',
                             'inference', 'search', 'linear_layer']
            output = torch.tensor([.1, .2, .7])[None, :, None, None].repeat(1, 1, h, w)
            output[0, :, -1, -1] = torch.tensor([.1, .8, .1])
            if mode == 'nonfinite':
                output[0, 0, 0, 0] = float('nan')
            return output

        api.core = SimpleNamespace(faiss=SimpleNamespace(GpuIndexFlatIP=Index,
                                                         StandardGpuResources=object),
                                   linear_layer=classifier)
        api.linear = SimpleNamespace(linear_layer=classifier)
        api.test = SimpleNamespace(inference=inference)
        return api

    bridge._runtime = runtime
    semantic_worker.main()


class RNSTests(unittest.TestCase):
    """Use the real S1 CLI, RNS bridge, worker streams, numeric archive and evaluator."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.visual = VisualSupportTests()
        self.visual.prepare(self.root)
        self.case = self.visual.case
        self.options = [*self.case.options, '--rns-support', str(self.visual.manifest)]
        self.mode = self.root / 'fixture.txt'
        self.mode.write_text('normal')
        self.spec = dict(kind='rns', worker_python=sys.executable, source_root=str(self.root),
                         clip_checkpoint=str(self.root / 'clip.bin'),
                         labels={'17': 'element', '42': 'wall defect', '57': 'other surface'})
        self.case.fixture.config['segmenters']['rns'] = self.spec
        self.coco = self.visual.coco
        self.candidates = {57: [88], 42: [89, 92], 17: [88, 89]}
        for key in (88, 89, 92):
            self.coco['annotations'].append(dict(
                id=key * 10 + 4, image_id=key, category_id=57 if key == 88 else 42,
                segmentation=[[6, 0, 7, 0, 7, 2, 6, 2]]))
        self.freeze()
        self.launches = []
        original = s1.remote._worker_launch

        def launch(config):
            exe, root, env, command = original(config)
            if config['kind'] == 'rns':
                self.launches.append('init' if 'support' in config else 'preflight')
                # The prepared CPU dependencies and network guard are on PYTHONPATH.
                env['PYTHONPATH'] = original(dict(config, kind='fixture'))[2]['PYTHONPATH']
                script = 'from tests.test_semantic_adapters import _rns_fixture; _rns_fixture()'
                command = [str(exe), '-s', '-B', '-u', '-c', script]
            return exe, root, env, command

        worker = patch.object(s1.remote, '_worker_launch', launch)
        worker.start()
        self.addCleanup(worker.stop)

    def freeze(self):
        atomic_json(self.root / 'coco.json', self.coco)
        data = PreparedData(self.root / 'dataset.json', splits=('train',))
        self.head = s1._project_head(self.visual.domain, data.categories)
        frozen = s1.visual.freeze(data, self.head, self.candidates, visual=False)
        atomic_json(self.visual.manifest, frozen)

    def invoke(self, name, **kwargs):
        return self.case.invoke(name, options=self.options, **kwargs)

    def test_two_targets_parity_trace_and_replay(self):
        baseline = self.case.invoke('controls')
        self.assertEqual((baseline['records'], self.launches), (12, []))
        batch = self.invoke('rns')
        self.assertEqual((batch['records'], self.launches), (14, ['preflight', 'init', 'init']))
        self.assertNotIn('visual_comparison', batch)
        for before, after in zip(baseline['frames'], batch['frames']):
            self.assertEqual(set(after['methods']), {*s1.BATCH_METHODS, 'rns'})
            for name in s1.BATCH_METHODS:
                for field in ('cache_key', 'artifact_sha256'):
                    self.assertEqual(before['methods'][name][field], after['methods'][name][field])
            unit = self.case.units(Path(after['run_path']).parent)['rns']
            trace = unit['rns']
            self.assertEqual(trace['class_ids'], [57, 42, 17])
            self.assertEqual(trace['selected_counts'], [1, 1, 2])
            self.assertEqual((trace['steps'], trace['fit_samples']), (700, 22))
            self.assertEqual(trace['selected'], [dict(image_id=88, class_ids=[57, 17]),
                                                 dict(image_id=89, class_ids=[42, 17])])
            self.assertEqual(set(trace['seconds']), {'support', 'index', 'search', 'fit',
                                                     'prediction'})
            self.assertTrue(all(v >= 0 for v in trace['seconds'].values()))
            with np.load(unit['cache_artifact'], allow_pickle=False) as arrays:
                rows = arrays['extra__neighbors'][0]
                self.assertEqual(rows.tolist(), [4, 2, 5, 0])
                decoded = [(trace['selected'][i // 3]['image_id'], trace['class_ids'][i % 3])
                           for i in rows]
                self.assertEqual(decoded, [(89, 42), (88, 17), (89, 17), (88, 57)])
                self.assertEqual(arrays['extra__fit_rows'].tolist(), [0, 2, 4, 5])
                self.assertFalse(arrays['predictions'][0].any())  # Valid empty class.
                self.assertTrue(arrays['covered'].all())
        with patch.object(s1, '_attempt_frame', side_effect=AssertionError):
            replay = self.invoke('again', resume='rns')
        self.assertEqual(replay['counts']['reused'], 2)
        self.assertEqual(self.launches.count('init'), 2)

    def request(self, mode):
        self.mode.write_text(mode)
        data = PreparedData(self.root / 'dataset.json')
        manifest = dict(path=str(self.visual.manifest), sha256=sha256(self.visual.manifest))
        support = s1.rns.Support(data, self.head, self.case.images[:2], manifest)
        check = s1.rns.check(self.case.fixture.config, self.head, support)
        self.assertEqual(check['status'], 'resources_checked', check.get('reason'))
        rgb = np.arange(5 * 9 * 3, dtype=np.uint8).reshape(5, 9, 3)
        with s1.remote.SemanticPool(log_dir=self.root) as pool:
            arrays, meta = s1._native_prediction(pool, check, rgb, {}, support=support)
        trace = s1.rns.evidence(check, arrays, meta, hash_array(rgb))
        return arrays, trace

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_pinned_upstream_calls(self):
        self.compare_authors()

    def use_sam21(self):
        self.mode.write_text('pinned')
        self.spec.update(variant='sam21', sam_checkpoint='sam2.1_hiera_large.pt',
                         sam_sha256='0' * 64)

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_sam3_point_extension_with_substituted_predictor(self):
        self.spec.update(variant='sam3', sam_checkpoint='sam3.pt', sam_sha256='0' * 64,
                         sam3_root=str(self.root), sam3_bpe='bpe.gz', sam3_bpe_sha256='1' * 64)
        arrays, trace = self.compare_authors()
        self.assertEqual(trace['proposals']['batches'], [32] * 32)
        self.assertEqual(arrays['extra__neighbors'].shape, (3, 4))

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_real_sam21_generator_points_without_weights(self):
        """Use upstream batching, transforms, filters, RLE and NMS. Stub the predictor."""
        import torch

        root = Path(os.environ['RNS_CONTRACT_ROOT']).resolve()
        bridge = importlib.import_module('scripts.real_eval.2026-12-21_rns_worker')
        bridge._checkout(root)
        cfg = dict(variant='sam21', sam_checkpoint=str(self.mode), sam_sha256=sha256(self.mode))
        checked = dict(files={}, sources={})
        bridge._proposal_assets(cfg, checked, root)
        with patch.object(sys, 'path', [str(root), *sys.path]):
            try:
                from omegaconf import OmegaConf
                from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            except ImportError as error:
                self.skipTest(f'Optional SAM2 generator dependencies: {error}')
            api = SimpleNamespace(torch=torch, cfg=OmegaConf.load(root / 'configs/clip.yaml'))
            bridge._proposal_api(api, cfg, checked)
        generator = SAM2AutomaticMaskGenerator(
            model=SimpleNamespace(image_size=64, device='cpu'), points_per_side=32,
            points_per_batch=512, pred_iou_thresh=.4, stability_score_thresh=.4,
            multimask_output=False)
        calls = []

        def predict(points, labels, *, multimask_output, return_logits):
            self.assertTrue(return_logits and not multimask_output and labels.eq(1).all())
            calls.append(points[:, 0].numpy())
            logits = torch.full((512, 1, 40, 72), -3.)
            logits[0, :, 4:25, 5:31] = 3.
            scores = torch.zeros((512, 1))
            scores[0] = .9
            return logits, scores, logits[:, :, :2, :2]

        image = np.arange(40 * 72 * 3, dtype=np.uint8).reshape(40, 72, 3) / np.float32(255)
        model = SimpleNamespace(mask_generator=generator)
        trace = bridge.Trace(SimpleNamespace(torch=torch, core=SimpleNamespace(faiss=None)),
                             model, [3, 5], s1.rns.recipe('sam21'))
        trace.rgb, trace.generate = image, generator.generate
        with patch.object(generator.predictor, '_predict', predict), \
                patch.object(generator.predictor, 'set_image') as receive, \
                patch.object(torch.cuda, 'synchronize'):
            masks = trace._generate(image)
        receive.assert_called_once()
        np.testing.assert_array_equal(receive.call_args.args[0], image)
        self.assertEqual([len(points) for points in calls], [512, 512])
        expected = [[2 * x + 1, 2 * y + 1] for y in range(32) for x in range(32)]
        np.testing.assert_allclose(np.concatenate(calls), expected, atol=1e-5, rtol=0)
        self.assertEqual((len(masks), masks[0]['area']), (1, 21 * 26))
        print('SAM2 real generator', trace.proposals, 'image xy first/last',
              trace.arrays['points'][[0, -1]].tolist())

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_pinned_regions_and_empty_proposals(self):
        self.use_sam21()
        for mode, count, regions in (('pinned', 4, 3), ('pinned-empty', 0, 1)):
            with self.subTest(mode=mode):
                # Each direct call also gets a fresh cache directory.
                with patch.object(s1.rns, 'evidence', wraps=s1.rns.evidence) as verify:
                    arrays, trace = self.compare_authors(mode)
                info = trace['proposals']
                self.assertEqual((info['points'], info['batches']), (1024, [512, 512]))
                self.assertEqual((info['raw_masks'], info['regions']), (count, regions))
                self.assertEqual(arrays['extra__masks'].shape, (count, 448, 806))
                self.assertEqual(arrays['extra__neighbors'].shape, (regions, 4))
                self.assertEqual(np.unique(arrays['extra__region_map']).tolist(),
                                 list(range(regions)))
                self.assertEqual(trace['geometry']['resized_hw'], [448, 806])
                if count:
                    self.assertGreater(info['unassigned_pixels'], 0)
                    self.assertEqual(arrays['extra__region_map'][0, 0], 1)
                    self.assertEqual(arrays['extra__region_map'][0, -1], 2)
                    check, _, meta, rgb_hash = verify.call_args.args
                    for field in ('region_map', 'masks', 'points', 'neighbors'):
                        with self.subTest(field=field), self.assertRaises(ValueError):
                            name = 'extra__' + field
                            altered = dict(arrays)
                            altered[name] = np.zeros_like(arrays[name])
                            s1.rns.evidence(check, altered, meta, rgb_hash)

    def test_region_relabel_full_coverage_and_overflow(self):
        masks = np.zeros((3, 4, 8), bool)
        masks[0, :, :4] = True
        masks[1, 0, 0] = True
        masks[2, :, 4:] = True
        regions, uncovered = s1.rns.region_map(masks)
        self.assertEqual(uncovered, 0)
        np.testing.assert_array_equal(regions, masks[2].astype(int))
        with self.assertRaisesRegex(ValueError, 'uint8 pooling'):
            s1.rns.region_map(np.eye(257, dtype=bool).reshape(257, 1, 257))

    def compare_authors(self, mode='pinned'):
        # Prepare the direct input from the original procedural COCO, independently of
        # Support, worker archives and predictions. The reference runs first.
        data = PreparedData(self.root / 'dataset.json', splits=('train',))
        raw = dict(target=np.arange(135, dtype=np.uint8).reshape(5, 9, 3))
        ids = [88, 89, 92]
        classes = [57, 42, 17]
        for i, key in enumerate(ids):
            rgb, bits, opaque = data.load_image(key)
            labels = np.full(bits.shape, 255, np.uint8)
            for j, category in enumerate(classes):
                if key in self.candidates[category]:
                    labels[opaque & (bits == 1 << data.category_to_channel[category])] = j
            raw[f'rgb_{i}'], raw[f'labels_{i}'] = rgb, labels
        np.savez(self.root / 'raw.npz', **raw)
        variant = self.spec.get('variant', 'patch')
        script = ('from tests.test_semantic_adapters import _direct_rns, Path, sys; '
                  '_direct_rns(Path(sys.argv[1]), *sys.argv[2:])')
        subprocess.run([sys.executable, '-s', '-B', '-c', script, str(self.root), variant, mode],
                       check=True)
        arrays, trace = self.request(mode)
        with np.load(self.root / 'direct.npz', allow_pickle=False) as ref, \
                np.load(self.root / 'worker.npz', allow_pickle=False) as actual:
            self.assertEqual(set(actual), set(ref))
            errors = {}
            for key in ref:
                expected, value = ref[key], actual[key]
                np.testing.assert_array_equal(expected, value, err_msg=key)
                valid = np.isfinite(expected)
                errors[key] = float(np.max(np.abs(expected[valid].astype(float) - value[valid])))
            self.assertEqual([ids[i] for i in ref['selected']],
                             [s['image_id'] for s in trace['selected']])
            self.assertEqual(list(ref['patches'].shape), [1, 512, 28, 51])
            fitted = np.unique(ref['neighbors'])
            np.testing.assert_array_equal(ref['fit'][:len(fitted)], ref['bank'][fitted])
            np.testing.assert_array_equal(ref['neighbors'], arrays['extra__neighbors'])
            np.testing.assert_array_equal(ref['argmax'], arrays['extra__argmax'])
            np.testing.assert_array_equal(ref['scores'], arrays['scores'])
            if variant != 'patch':
                np.testing.assert_array_equal(ref['regions'], arrays['extra__region_map'])
            print('RNS direct', variant, mode, json.dumps(errors), 'argmax disagreements',
                  np.count_nonzero(ref['argmax'] != arrays['extra__argmax']),
                  'max sum error', abs(arrays['scores'].sum(0) - 1).max(), json.dumps(trace))
        self.assertEqual(trace['class_ids'], classes)
        scores = arrays['scores']
        self.assertEqual(scores.dtype, np.float32)
        self.assertTrue(np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1)
        np.testing.assert_allclose(scores.sum(0), 1., atol=1e-6, rtol=0)
        self.assertEqual(arrays['covered'].sum(), 45)
        for channel, mask in enumerate(arrays['predictions']):
            np.testing.assert_array_equal(mask, scores.argmax(0) == channel)
        self.assertEqual(arrays['scores'].shape, (3, 5, 9))
        self.assertEqual(trace['patch_hw'], [28, 51])
        self.assertEqual(trace['fit_rows'], [0, 2, 4, 5])
        self.assertEqual(trace['selected_counts'], [1, 1, 2])
        self.assertEqual(trace['steps'], 700)
        return arrays, trace

    def test_native_geometry_and_invalid_outputs(self):
        arrays, trace = self.request('good')
        self.assertEqual(trace['patch_hw'], [2, 3])
        self.assertEqual(arrays['extra__neighbors'].shape, (6, 4))
        scores = arrays['scores']
        self.assertEqual((scores.dtype, scores.shape), (np.float32, (3, 5, 9)))
        np.testing.assert_array_equal(scores[:, -1, -1], np.array([.1, .8, .1], np.float32))
        np.testing.assert_array_equal(np.argwhere(arrays['predictions'][1]), [[4, 8]])
        for mode, reason in (('empty', 'retrieval'), ('negative', 'retrieval'),
                             ('outside', 'retrieval'), ('absent', 'retrieval'),
                             ('fit', 'Classifier inputs'), ('nonfinite', 'finite native')):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, reason):
                self.request(mode)
        with self.assertRaisesRegex(NotImplementedError, 'after Resize'):
            self.request('vanish')

    def test_ancestor_in_unused_tail_rejected_before_preflight(self):
        self.use_sam21()
        row = self.case.images[-1]  # Third candidate, absent from the selected bank.
        parent = self.visual._ancestor(row, self.case.fixture.rgb)
        self.assertNotEqual(sha256(parent), sha256(self.root / 'frame.png'))
        self.freeze()
        self.visual._link(row, parent_image_id=777)
        with patch.object(s1.remote, '_worker_launch', side_effect=AssertionError) as worker, \
                patch.object(s1, '_resume_frames', side_effect=AssertionError) as reuse:
            run = self.invoke('leak', code=1)
        worker.assert_not_called()
        reuse.assert_not_called()
        self.assertIn('overlaps VAL 2 on decoded RGB', run['reason'])
        self.assertEqual(run['records'], 0)
        print('RNS unselected overlap', run['status'], run['records'], run['reason'])

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_region_order_switch_and_damaged_masks(self):
        self.use_sam21()

        def by_id(batch):
            self.assertEqual(batch['records'], 14)
            self.assertFalse(batch['counts']['reused'])
            return {row['image_id']: self.case.units(Path(row['run_path']).parent)
                    for row in batch['frames']}

        first = by_id(self.invoke('first', ids=['2', '7']))
        reverse = by_id(self.invoke('reverse', ids=['7', '2']))
        self.assertEqual(self.launches.count('init'), 4)
        self.spec['variant'] = 'patch'
        patch_run = by_id(self.invoke('patch', ids=['7', '2'], resume='reverse'))
        self.assertEqual(self.launches.count('init'), 6)
        self.assertNotEqual(first[2]['rns']['rns']['proposals']['masks_sha256'],
                            first[7]['rns']['rns']['proposals']['masks_sha256'])
        for key in (2, 7):
            region = first[key]['rns']
            self.assertNotEqual(region['cache_key'], patch_run[key]['rns']['cache_key'])
            self.assertEqual(region['rns']['selected'], patch_run[key]['rns']['rns']['selected'])
            for name in [*s1.BATCH_METHODS, 'rns']:
                for field in ('cache_key', 'artifact_sha256'):
                    self.assertEqual(first[key][name][field], reverse[key][name][field])
                    if name != 'rns':
                        self.assertEqual(first[key][name][field], patch_run[key][name][field])
            print('RNS order', key, region['cache_key'],
                  region['rns']['proposals']['masks_sha256'])

        self.use_sam21()
        archive = Path(first[2]['rns']['cache_artifact'])
        with np.load(archive, allow_pickle=False) as saved:
            values = dict(saved)
        values['extra__masks'][0, 0, 0] ^= True
        np.savez(archive, **values)
        damaged = self.case.file_hashes(self.root / 'first')
        bad = self.invoke('damaged', ids=['2', '7'], resume='first', code=1)
        self.assertIn('Artifact SHA-256 mismatch', bad['frames'][0]['reason']['integrity'])
        self.assertEqual(bad['counts']['reused'], 1)
        self.assertFalse(bad['frames'][0]['methods']['rns']['reused'])
        failed = self.case.file_hashes(self.root / 'damaged')
        retry = self.invoke('retry', ids=['2', '7'])
        self.assertEqual(retry['records'], 14)
        self.assertEqual(self.case.file_hashes(self.root / 'first'), damaged)
        self.assertEqual(self.case.file_hashes(self.root / 'damaged'), failed)
        print('RNS damaged', bad['status'], bad['records'], bad['counts'],
              'retry', retry['status'], retry['records'])

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_first_labels_restore_masks_without_inference(self):
        self.use_sam21()
        after = self._check_first_labels()
        self.assertEqual(after['records'], 7)
        print('RNS first labels', after['grid']['known_pixels'], 'reused',
              after['methods']['rns']['reused'], 'inits', self.launches.count('init'))

    def test_partial_worker_failure_keeps_matched_frames(self):
        self.mode.write_text('one-fails')
        batch = self.invoke('partial', code=1)
        self.assertEqual(batch['records'], 13)
        failed, done = batch['frames']
        self.assertIn('fixture query failure', failed['methods']['rns']['reason'])
        self.assertEqual(done['methods']['rns']['status'], 'completed')
        self.assertEqual([r['completed'] for r in batch['methods']], [2] * 6 + [1])
        pair = next(r for r in batch['paired_differences'] if r['class_id'] == 42
                    and r['left'] == 'sam3' and r['right'] == 'rns')
        self.assertEqual((pair['frame_count'], pair['building_count'], pair['left_only']),
                         (1, 1, 1))
        self.assertEqual({r['image_id'] for r in batch['classes'] if r['segmenter'] == 'rns'},
                         {2})

    def test_grid_and_visual_are_independent(self):
        other = self.root / '2026-12-21-visual.json'
        self.visual.manifest = other
        self.visual.freeze()
        grid = GridDiagnosticsTests()
        grid.prepare(self.root)
        self.options += ['--yoloe-visual-support', str(other), '--s2-grid', str(grid.path)]
        with grid.workers(self.case.fixture):
            batch = self.invoke('combined', ids=['2'])
        self.assertEqual(batch['records'], 9)
        self.assertEqual(batch['visual_comparison']['exact_frame_classes'], 1)
        diag = batch['frames'][0]['s2']
        self.assertEqual(diag['shift']['status'], 'completed')
        self.assertEqual(diag['methods']['rns']['status'], 'not_applicable')
        self.assertEqual({r['class_id'] for r in diag['classes'] if r['segmenter'] == 'rns'},
                         {57, 42, 17})

    def test_interrupted_rns_preserves_controls(self):
        with patch.object(s1.remote.SemanticPool, 'predict_rns', side_effect=KeyboardInterrupt):
            batch = self.invoke('stopped', code=130)
        self.assertEqual((batch['status'], batch['records']), ('interrupted', 6))
        self.assertEqual(batch['counts']['attempted'], 1)
        self.assertEqual(batch['frames'][0]['methods']['rns']['status'], 'interrupted')

    def test_unavailable_and_integrity(self):
        def blocked(name, reason, code=2):
            batch = self.invoke(name, ids=['2'], code=code)
            self.assertEqual(batch['records'], 6)
            method = batch['frames'][0]['methods']['rns']
            self.assertEqual(method['status'], 'blocked' if code == 2 else 'failed')
            self.assertIn(reason, method['reason'])

        self.spec['worker_python'] = str(self.root / 'absent-python')
        blocked('runtime', 'worker_python')
        self.spec['worker_python'] = sys.executable
        self.mode.write_text('changed-pin')
        blocked('wrong', 'wrong RNS revision', code=1)
        self.spec['variant'] = 'sam3'
        blocked('sam3-absent', 'sam3 requires local sam_checkpoint')
        self.candidates[57] = []
        self.freeze()
        blocked('missing', 'COCO IDs [57]')
        self.assertEqual(self.launches, ['preflight'])
        with self.assertRaisesRegex(ValueError, 'single text'):
            s1.rns.vocabulary(self.head, dict(self.spec['labels'], **{'17': 'a;b'}))

    def test_reject_coverage_override_before_publication(self):
        def compare(name, **options):
            return self.invoke(name, ids=['2'], **options)

        with patch.object(s1.rns, 'evidence', wraps=s1.rns.evidence) as verify:
            clean = compare('clean')['frames'][0]['methods']['rns']
        self.assertEqual(clean['covered_pixels'], 28)
        check, arrays, meta, rgb_hash = verify.call_args.args
        with self.assertRaisesRegex(ValueError, 'Unexpected RNS native arrays'):
            extra = dict(arrays, extra__covered=arrays['covered'])
            s1.rns.evidence(check, extra, meta, rgb_hash)
        # A bad decision or partial coverage must also fail without an extra array.
        for field in ('predictions', 'covered'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = dict(arrays)
                altered[field] = np.zeros_like(arrays[field])
                s1.rns.evidence(check, altered, meta, rgb_hash)

        original = s1.remote.SemanticPool._request

        def inject(pool, operation, **payload):
            response = original(pool, operation, **payload)
            if operation == 'predict_rns':
                path = payload['output_path']
                with np.load(path, allow_pickle=False) as archive:
                    values = dict(archive)
                values['extra__covered'] = np.zeros(values['scores'].shape[1:], bool)
                np.savez(path, **values)
            return response

        with patch.object(s1.remote.SemanticPool, '_request', inject):
            bad = compare('bad', code=1)
        self.assertEqual((bad['status'], bad['records']), ('incomplete', 6))
        frame, = bad['frames']
        self.assertEqual(frame['methods']['rns']['status'], 'failed')
        folder = Path(frame['run_path']).parent
        self.assertEqual(set(self.case.units(folder)), set(s1.BATCH_METHODS))
        key = clean['cache_key']
        self.assertFalse((folder / 'cache/records' / (key + '.json')).exists())
        self.assertFalse((folder / 'cache/objects' / (key + '.npz')).exists())
        self.assertFalse(any(r['frame_count'] for r in bad['paired_differences']
                             if 'rns' in (r['left'], r['right'])))

        self.launches.clear()
        retry = compare('retry', resume='bad')
        self.assertEqual((retry['records'], self.launches.count('init')), (7, 1))
        restored = retry['frames'][0]['methods']['rns']
        for field in ('cache_key', 'artifact_sha256', 'covered_pixels'):
            self.assertEqual(restored[field], clean[field])
        row = next(r for r in retry['classes'] if r['segmenter'] == 'rns' and r['class_id'] == 17)
        self.assertEqual((row['tp'], row['fp'], row['fn'], row['f1']), (22, 0, 0, 1.))
        with patch.object(s1, '_attempt_frame', side_effect=AssertionError):
            replay = compare('replay', resume='retry')
        self.assertEqual(replay['counts']['reused'], 1)

    @unittest.skipUnless(os.environ.get('RNS_CONTRACT_ROOT'), 'Optional pinned RNS checkout')
    def test_native_freeze_preserves_single_pixel(self):
        from PIL import Image

        path = self.root / 'train-89.png'
        Image.fromarray(np.full((448, 448, 3), 113, np.uint8)).save(path)
        row = next(r for r in self.case.images if r['image_id'] == 89)
        row.update(width=448, sha256=sha256(path))
        self.case.write_images()  # Keep the procedural crop records at 4 x 4.
        row['height'] = 448
        atomic_json(self.root / 'manifest.json', dict(images=self.case.images))
        next(r for r in self.coco['images'] if r['id'] == 89).update(width=448, height=448)
        self.coco['annotations'] = [
            a for a in self.coco['annotations'] if (a['image_id'], a['category_id']) != (89, 42)]
        self.coco['annotations'].append(dict(
            id=894, image_id=89, category_id=42,
            segmentation=[[102, 100, 103, 100, 103, 101, 102, 101]]))
        atomic_json(self.root / 'coco.json', self.coco)
        data = PreparedData(self.root / 'dataset.json', splits=('train',))
        _, packed, opaque = data.load_image(89)
        mask = opaque & (packed == 1 << data.category_to_channel[42])
        np.testing.assert_array_equal(np.argwhere(mask), [[100, 102]])
        candidates = {57: [88], 42: [89], 17: [88, 89, 92]}
        with self.assertRaisesRegex(ValueError, 'disappears on the YOLOE prompt grid'):
            s1.visual.freeze(data, self.head, candidates)
        with patch.object(s1.visual.yoloe, 'visual_inputs', side_effect=AssertionError):
            frozen = s1.visual.freeze(data, self.head, candidates, visual=False)
            atomic_json(self.visual.manifest, frozen)
            arrays, trace = self.request('pinned')
        self.assertEqual(trace['class_ids'], [57, 42, 17])
        self.assertEqual(trace['selected_counts'], [1, 1, 2])
        self.assertEqual(trace['steps'], 700)
        self.assertEqual(arrays['scores'].shape, (3, 5, 9))

    def _unlabeled_target(self):
        path = self.root / 'coco.json'
        annotations = [a for a in self.coco['annotations'] if a['image_id'] != 7]
        atomic_json(path, dict(self.coco, annotations=annotations))
        first = self.invoke('unknown', ids=['7'], mask=[], code=2)
        frame, = first['frames']
        self.assertEqual((frame['status'], frame['records'], frame['grid']['known_pixels']),
                         ('unavailable', 7, 0))
        atomic_json(path, self.coco)
        self.launches.clear()
        return frame

    def _check_first_labels(self):
        before = self._unlabeled_target()
        saved = self.case.file_hashes(self.root / 'unknown')
        with patch.object(s1, '_native_prediction', wraps=s1._native_prediction) as infer:
            scored = self.invoke('labeled', ids=['7'], mask=[], resume='unknown')
        self.assertEqual(infer.call_count, 0)
        self.assertNotIn('init', self.launches)
        self.assertFalse(read_json(self.root / 'labeled/run.json')['inference_performed'])
        after, = scored['frames']
        self.assertEqual((after['records'], after['grid']['known_pixels']), (7, 23))
        self.assertNotEqual(before['input_cache_key'], after['input_cache_key'])
        for name, method in before['methods'].items():
            self.assertTrue(after['methods'][name]['reused'])
            for field in ('cache_key', 'artifact_sha256'):
                self.assertEqual(after['methods'][name][field], method[field])
        self.assertEqual(saved, self.case.file_hashes(self.root / 'unknown'))
        return after

    def test_rescore_first_labels(self):
        self._check_first_labels()

    def test_rescore_first_labels_with_grid(self):
        grid = GridDiagnosticsTests()
        grid.prepare(self.root)
        self.options += ['--s2-grid', str(grid.path)]
        with grid.workers(self.case.fixture):
            after = self._check_first_labels()
        self.assertTrue(after['s2']['shift']['reused'])

    def test_first_labels_detect_damaged_archive(self):
        frame = self._unlabeled_target()
        folder = Path(frame['run_path']).parent
        archive = Path(self.case.units(folder)['rns']['cache_artifact'])
        archive.write_bytes(b'corrupt')
        saved = self.case.file_hashes(self.root / 'unknown')
        retry = self.invoke('retry', ids=['7'], mask=[], resume='unknown', code=1)
        self.assertIn('Artifact SHA-256 mismatch', retry['frames'][0]['reason']['integrity'])
        self.assertEqual(self.launches.count('init'), 1)
        self.assertFalse(retry['frames'][0]['methods']['rns']['reused'])
        self.assertEqual(saved, self.case.file_hashes(self.root / 'unknown'))

    def test_rescore_then_mask_and_source_invalidation(self):
        def compare(name, parent=None):
            batch = self.invoke(name, ids=['2'], resume=parent)
            frame = batch['frames'][0]
            row = next(r for r in batch['classes']
                       if r['segmenter'] == 'rns' and r['class_id'] == 42)
            method = frame['methods']['rns']
            return method['cache_key'], method['artifact_sha256'], row['fn']

        before = compare('before')
        self.coco['annotations'].pop(2)
        atomic_json(self.root / 'coco.json', self.coco)
        with patch.object(s1.remote.SemanticPool, '_infer', side_effect=AssertionError), \
                patch.object(s1, '_native_prediction', side_effect=AssertionError):
            after = compare('labels', 'before')
        self.assertEqual(before[:2], after[:2])
        self.assertEqual((before[2], after[2]), (2, 1))
        self.assertFalse(read_json(self.root / 'labels/run.json')['inference_performed'])
        self.coco['annotations'][-1]['segmentation'] = [[6, 0, 7, 0, 7, 3, 6, 3]]
        atomic_json(self.root / 'coco.json', self.coco)
        with patch.object(s1, '_frame_checks', side_effect=AssertionError):
            stale = self.invoke('stale', ids=['2'], resume='labels', code=1)
        self.assertIn('Frozen TRAIN', stale['reason'])
        self.freeze()
        mask = compare('refrozen', 'labels')
        self.assertNotEqual(after[0], mask[0])
        self.mode.write_text('other upstream digest')
        changed = compare('source', 'refrozen')
        self.assertNotEqual(mask[0], changed[0])
        self.assertEqual(self.launches.count('init'), 3)


if __name__ == "__main__":
    unittest.main()
