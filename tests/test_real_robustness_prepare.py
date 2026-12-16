"""Review preparation preserves frozen data, unknown labels, and GT-only selection."""
import builtins
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image

from facade_change.history_features import Fingerprints
from scripts.real_eval import robustness_prepare as prep
from scripts.real_eval import robustness_run as runner
from scripts.real_eval.robustness_common import atomic_json, load_pair, load_prepared, load_selection, sha256


def fixture(base):
    run, snapshot = base / "source", base / "snapshot"
    (run / "maps").mkdir(parents=True)
    snapshot.mkdir()
    sequences, frames, records, reads = {}, {}, [], []
    for number, building in enumerate(("A", "B<script>alert(1)</script>")):
        identifier = f"real-{number:024x}-x0-y0"
        sequences[identifier] = dict(sequence_id=identifier, building_id=building, view_id=f"view{number}",
                                     domain="real", split="val", crop_xywh=[0, 0, 12, 8],
                                     frames=[dict(image_id=number*10+i, year=2000+i) for i in range(4)])
        for i in range(4):
            rgb = np.full((8, 12, 3), 80+i*10+number*20, np.uint8)
            bits = np.ones((8, 12), np.uint16)
            if i >= 1:
                bits[1:4, 2:5] = 3
            if i == 3:
                bits[:] = 0
            bits[6:, 9:] = 0
            support = np.ones((8, 12), bool)
            support[:, -1] = False
            frames[(identifier, i)] = dict(rgb=rgb, packed=bits, support=support)
        for i in (1, 2, 3):
            old, new = frames[(identifier, i-1)], frames[(identifier, i)]
            unit_id = f"rgb-{number}-{i}"
            path = run / "maps" / (unit_id + ".npz")
            np.savez_compressed(path, reference=old["rgb"], source=new["rgb"], support=old["support"] & new["support"],
                                scores=np.array([{"poison": "do not read score arrays"}], object),
                                labels=np.array([{"poison": "never use placeholder GT"}], object))
            records.append(dict(unit_id=unit_id, sequence_id=identifier, building_id=building, frame=i, domain="real", split="val",
                                method="rgb_diff", variant="frozen", mode="previous", target="step_event", status="completed",
                                artifact_path=str(path.relative_to(run)), artifact_sha256=sha256(path)))
    records.append(dict(records[0], unit_id="failed", sequence_id="real-ffffffffffffffffffffffff-x0-y0", status="failed", artifact_path="missing.npz"))
    for domain, split in (("real", "test"), ("real", "train"), ("synthetic", "val")):
        records.append(dict(records[0], unit_id="FORBIDDEN-"+split+domain, sequence_id="FORBIDDEN", domain=domain, split=split,
                            artifact_path="missing.npz"))
    config = {"methods": ["rgb_diff", "msdzip_abs"], "dataset": "FAKE_DATASET_DO_NOT_OPEN"}
    contract = {"config": config, "inputs": {"files_sha256": {}}, "sequence_ids": list(sequences) + [records[6]["sequence_id"]]}
    atomic_json(run / "resolved_config.json", config)
    atomic_json(run / "experiment_contract.json", contract)
    atomic_json(snapshot / "2026-10-17_source_units.json", records)
    atomic_json(snapshot / "2026-10-17_quick_summary.json", {"source_run": str(run), "calibration": [{"threshold": .5}]})

    def adapter(got_config, selected, got_contract):
        assert got_config == config and got_contract == contract
        assert set(selected) == set(sequences)
        def loader(sequence, index):
            reads.append((sequence["sequence_id"], index))
            return frames[(sequence["sequence_id"], index)]
        return sequences, loader, {"categories": [{"id": 3, "name": "wall"}, {"id": 9, "name": "crack</script>"}],
                                   "category_to_channel": [{"category_id": 3, "channel": 0},
                                                           {"category_id": 9, "channel": 1}]}
    return run, snapshot, adapter, frames, records, reads


def tree_hashes(root):
    return {str(path.relative_to(root)): sha256(path) for path in root.rglob('*') if path.is_file()}


def prepared_dataset_metadata(directory):
    """Obtain channel metadata from the real provider without reading any RGB."""
    from facade_change.segmentation.data import PreparedData
    directory.mkdir()
    categories = [{"id": 9, "name": "crack</script>"}, {"id": 3, "name": "wall"}]
    image = dict(image_id=1, file_name="not-opened.png", image_path="not-opened.png",
                 sha256="a" * 64, height=8, width=12, building_id="metadata-facade",
                 view_id="metadata-view", metadata_status="reviewed", split="val")
    atomic_json(directory / "coco.json", dict(categories=categories, annotations=[],
                images=[dict(id=1, file_name="not-opened.png", height=8, width=12)]))
    atomic_json(directory / "manifest.json", dict(categories=categories, images=[image]))
    atomic_json(directory / "split.json", {})
    crop = dict(crop_id="1:0:0:12", image_id=1, image_sha256=image["sha256"],
                building_id=image["building_id"], view_id=image["view_id"], split="val",
                x=0, y=0, width=12, height=8, pad_right=0, pad_bottom=4)
    (directory / "crops.jsonl").write_text(json.dumps(crop) + "\n")
    atomic_json(directory / "dataset.json", dict(kind="semantic_crop_index", crop_size=12,
                source_coco="coco.json", source_coco_sha256=sha256(directory / "coco.json"),
                manifest="manifest.json", crops="crops.jsonl", split="split.json", categories=categories))
    with patch("facade_change.segmentation.data.load_rgb", side_effect=AssertionError("Metadata opened RGB")):
        data = PreparedData(directory, splits=("val",))
    return data.categories, data.metadata


class PreparationTests(unittest.TestCase):
    def prepare(self, run, snapshot, out, adapter):
        with contextlib.redirect_stdout(io.StringIO()):
            return prep.prepare(run, snapshot, out, input_adapter=adapter)

    def test_all_val_pairs_gt_and_frozen_inputs_no_model_import(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, adapter, frames, records, reads = fixture(base)
            before_run, before_snapshot = tree_hashes(run), tree_hashes(snapshot)
            original_frames = {key: {name: value.copy() for name, value in item.items()} for key, item in frames.items()}
            original_import = builtins.__import__
            def guarded(name, *args, **kwargs):
                if name == "torch" or name.startswith(("torch.", "transformers", "facade_change.methods")):
                    raise AssertionError("Preparation imported GPU/model stack: " + name)
                return original_import(name, *args, **kwargs)
            with patch('builtins.__import__', side_effect=guarded):
                manifest = self.prepare(run, snapshot, base / "prepared", adapter)
            self.assertEqual(manifest["summary"], dict(pairs=7, ready_pairs=6, facades=2, recommended_pairs=2))
            self.assertEqual(len(reads), 8)  # Each warped frame used once per chronology.
            self.assertEqual(before_run, tree_hashes(run))
            self.assertEqual(before_snapshot, tree_hashes(snapshot))
            for key, old in original_frames.items():
                for name, value in old.items():
                    np.testing.assert_array_equal(value, frames[key][name])
            self.assertTrue(all("FORBIDDEN" not in row['sequence_id'] for row in manifest['pairs']))
            self.assertEqual(len(manifest['source_records']), len(records))  # Metadata provenance retained.
            for row in manifest["pairs"]:
                if row["status"] != "ready":
                    continue
                arrays = load_pair(base / "prepared", row)
                old, new = frames[(row["sequence_id"], row["frame"]-1)], frames[(row["sequence_id"], row["frame"])]
                np.testing.assert_array_equal(arrays["reference"], old["rgb"])
                np.testing.assert_array_equal(arrays["source"], new["rgb"])
                self.assertTrue(np.all(arrays['labels'][~arrays['support']] == 255))
                for name in ("exposure", "shadow"):
                    np.testing.assert_array_equal(arrays[name][~arrays['support']], arrays['source'][~arrays['support']])
                if row["frame"] == 1:
                    self.assertEqual(row["positive_pixels"], 9)
                    self.assertTrue(row["recommended"])
                elif row["frame"] == 2:
                    self.assertEqual(row["positive_pixels"], 0)
                    self.assertGreater(row["negative_pixels"], 0)
                else:
                    self.assertTrue(np.all(arrays["labels"] == 255))
                    self.assertFalse(row["recommended"])
            self.assertEqual(manifest['source_summary']['calibration'], [{'threshold': .5}])
            self.assertEqual(manifest['category_to_channel'], [
                {'category_id': 3, 'channel': 0}, {'category_id': 9, 'channel': 1}])

    def test_actual_prepared_data_metadata_channel_list(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, original, *_ = fixture(base)
            categories, metadata = prepared_dataset_metadata(base / 'dataset-metadata')
            self.assertEqual(metadata['category_to_channel'], [
                {'category_id': 3, 'channel': 0}, {'category_id': 9, 'channel': 1}])
            def adapter(config, selected, contract):
                sequences, loader, provenance = original(config, selected, contract)
                provenance.update(categories=categories,
                                  category_to_channel=metadata['category_to_channel'],
                                  prepared_data=metadata)
                return sequences, loader, provenance
            manifest = self.prepare(run, snapshot, base / 'prepared', adapter)
            self.assertEqual(manifest['category_to_channel'], metadata['category_to_channel'])
            self.assertEqual(manifest['gt_provenance']['prepared_data'], metadata)
            row = next(row for row in manifest['pairs'] if row['status'] == 'ready')
            arrays = load_pair(base / 'prepared', row)
            self.assertEqual(row['positive_pixels'], 9)
            self.assertEqual(row['changed_channels'], [1])  # Channel 1 remains category 9.
            self.assertEqual(int(arrays['source_bits'][2, 3]), 3)  # Overlapping labels preserved.

    def test_equivalent_dict_mapping_preserves_schema_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, original, *_ = fixture(base)
            listed = self.prepare(run, snapshot, base / 'listed', original)
            # Reversed insertion order does not change the channel assignments.
            mapping = {'9': 1, '3': 0}
            def adapter(config, selected, contract):
                sequences, loader, provenance = original(config, selected, contract)
                provenance['category_to_channel'] = mapping
                return sequences, loader, provenance
            mapped = self.prepare(run, snapshot, base / 'mapped', adapter)
            self.assertEqual(mapped['category_to_channel'], mapping)
            self.assertIsInstance(mapped['category_to_channel'], dict)
            self.assertIsInstance(listed['category_to_channel'], list)
            self.assertEqual(listed['pairs'], mapped['pairs'])

    def test_mismatched_or_duplicate_channel_mapping_is_rejected(self):
        invalid = [
            [{'category_id': 3, 'channel': 1}, {'category_id': 9, 'channel': 0}],
            [{'category_id': 3, 'channel': 0}, {'category_id': 3, 'channel': 0},
             {'category_id': 9, 'channel': 1}],
            [{'category_id': 3, 'channel': 0}, {'category_id': 9, 'channel': 0}],
            [{'category_id': 3, 'channel': 0}],
            {'3': 1, '9': 0},
            {'3': 0, '9': 0},
            {'3': 0, '99': 1},
            {3: 0, '3': 0, '9': 1},
        ]
        for mapping in invalid:
            with self.subTest(mapping=mapping), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                run, snapshot, original, *_ = fixture(base)
                def adapter(config, selected, contract):
                    sequences, loader, provenance = original(config, selected, contract)
                    provenance['category_to_channel'] = copy.deepcopy(mapping)
                    return sequences, loader, provenance
                with self.assertRaises(ValueError):
                    self.prepare(run, snapshot, base / 'prepared', adapter)
                self.assertFalse((base / 'prepared' / 'manifest.json').exists())

    def test_repeat_is_deterministic_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, adapter, *_ = fixture(base)
            first = self.prepare(run, snapshot, base / "one", adapter)
            second = self.prepare(run, snapshot, base / "two", adapter)
            self.assertEqual(first, second)
            self.assertEqual(sha256(base / "one" / "manifest.json"), sha256(base / "two" / "manifest.json"))
            with self.assertRaises(FileExistsError):
                self.prepare(run, snapshot, base / "one", adapter)
            with self.assertRaises(FileExistsError):
                self.prepare(run, snapshot, run / "child", adapter)

    def test_gallery_binds_explicit_review_selection_and_escapes_html(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, adapter, *_ = fixture(base)
            self.prepare(run, snapshot, base / "prepared", adapter)
            root, manifest = load_prepared(base / "prepared")
            page = (root / "gallery.html").read_text()
            self.assertIn(sha256(root / 'manifest.json'), page)
            self.assertIn('loading="lazy"', page)
            self.assertNotIn('value="pair-', page.split('type="application/json">')[-1].split('</script>')[0])
            self.assertNotIn('B<script>alert(1)</script>', page)
            self.assertIn('B&lt;script&gt;alert(1)&lt;/script&gt;', page)
            self.assertNotIn(' checked', page)
            self.assertNotIn('https://', page)
            ready = [row for row in manifest['pairs'] if row['status'] == 'ready']
            selection = dict(schema_version=1, kind='real_robustness_selection', reviewed=True,
                             manifest_sha256=sha256(root / 'manifest.json'), pair_ids=[row['pair_id'] for row in ready])
            path = base / 'reviewed_selection.json'
            atomic_json(path, selection)
            self.assertEqual(len(load_selection(path, root, manifest)[1]), 6)
            for change in ({'pair_ids': []}, {'reviewed': False}, {'manifest_sha256': 'wrong'},
                           {'pair_ids': [next(row['pair_id'] for row in manifest['pairs'] if row['status'] == 'excluded')]}):
                atomic_json(path, {**selection, **change})
                with self.assertRaises(ValueError):
                    load_selection(path, root, manifest)

    def test_provenance_and_rgb_mismatch_rejected(self):
        for corruption in ('config', 'rgb', 'hash', 'traversal', 'split'):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                run, snapshot, adapter, frames, records, _ = fixture(base)
                if corruption == 'config':
                    atomic_json(run / 'resolved_config.json', {'different': True})
                elif corruption == 'rgb':
                    frames[next(iter(frames))]['rgb'][0, 0, 0] += 1
                elif corruption in ('hash', 'traversal'):
                    records[0]['artifact_sha256' if corruption == 'hash' else 'artifact_path'] = 'bad' if corruption == 'hash' else '../escape.npz'
                    atomic_json(snapshot / '2026-10-17_source_units.json', records)
                else:
                    inner = adapter
                    def adapter(config, selected, contract):
                        sequences, loader, provenance = inner(config, selected, contract)
                        sequences[next(iter(sequences))]['split'] = 'test'
                        return sequences, loader, provenance
                with self.assertRaises(ValueError):
                    self.prepare(run, snapshot, base / 'prepared', adapter)
                self.assertFalse((base / 'prepared' / 'manifest.json').exists())

    def test_concurrent_metadata_change_blocks_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run, snapshot, original, *_ = fixture(base)
            def adapter(config, selected, contract):
                result = original(config, selected, contract)
                with (snapshot / '2026-10-17_quick_summary.json').open('a') as stream:
                    stream.write('\n')
                return result
            with self.assertRaisesRegex(ValueError, 'метаданные изменились'):
                self.prepare(run, snapshot, base / 'prepared', adapter)
            self.assertFalse((base / 'prepared' / 'manifest.json').exists())
            self.assertEqual(json.loads((base / 'prepared' / 'run.json').read_text())['status'], 'failed')

    def test_recommendation_balances_facades_without_scores(self):
        rows = []
        for building in 'ABCDEF':
            for i in range(4):
                rows.append(dict(pair_id=building+str(i), building_id=building, status='ready', positive_pixels=100-i,
                                 changed_channels=[i % 2], reference_year=2000, source_year=2001+(i == 3),
                                 sequence_id=building+str(i), view_id=building, crop_xywh=[i*8, 0, 16, 16]))
        chosen = prep.recommend(rows)
        self.assertEqual(len(chosen), 12)
        for building in 'ABCDEF':
            self.assertEqual(sum(x.startswith(building) for x in chosen), 2)
        self.assertEqual(chosen, prep.recommend(list(reversed(rows))))
        rows.append(dict(rows[0], pair_id='no-event', positive_pixels=0))
        self.assertEqual(chosen, prep.recommend(rows))


def grayscale_mask_png(bits):
    """Pack one maximum sample at [3, 14] without Pillow expanding it to 8 bits."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    header = struct.pack(">IIBBBBB", 24, 16, bits, 0, 0, 0, 0)
    # Each row starts with filter 0. Samples are packed most significant first.
    sample = ((1 << bits) - 1) << ((24 - 1 - 14) * bits)
    rows = b"".join(b"\0" + (sample if y == 3 else 0).to_bytes(24 * bits // 8, "big")
                    for y in range(16))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class ReviewedPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.selection = self.root / "reviewed_selection.json"
        run, snapshot, adapter, *_ = fixture(self.root)
        self.prepared = self.root / "prepared"
        self.manifest = self.prepared / "manifest.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.doc = prep.prepare(run, snapshot, self.prepared, input_adapter=adapter)
        self.pair_id = self.doc["pairs"][0]["pair_id"]

    def select(self, doc):
        atomic_json(self.manifest, doc)
        atomic_json(self.selection, dict(schema_version=1, reviewed=True,
                                         manifest_sha256=sha256(self.manifest),
                                         pair_ids=[self.pair_id]))

    def test_source_controls_membership_before_opening_artifact(self):
        for field, value in (("domain", "synthetic"), ("split", "train"), ("split", "test"),
                             ("mode", "earliest"), ("target", "state"), ("method", "ssim"),
                             ("building_id", "other"), ("sequence_id", "other"), ("frame", 2),
                             ("status", "failed"), ("unit_id", "missing"), ("variant", "new")):
            doc = copy.deepcopy(self.doc)
            doc["source_records"][0][field] = value
            doc["pairs"][0]["split"] = "val"
            self.select(doc)
            with self.subTest(field=field, value=value), patch.object(
                    prep, "load_pair", side_effect=AssertionError), self.assertRaises(ValueError):
                prep.reviewed_pair(self.prepared, self.selection, self.pair_id, Fingerprints())
        self.doc["source_records"].append(self.doc["source_records"][0])
        self.select(self.doc)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            prep.reviewed_pair(self.prepared, self.selection, self.pair_id, Fingerprints())

    def test_exact_review_and_artifact_required(self):
        self.select(self.doc)
        with self.assertRaisesRegex(ValueError, "reviewed"):
            other = self.doc["pairs"][1]["pair_id"]
            prep.reviewed_pair(self.prepared, self.selection, other, Fingerprints())
        with self.manifest.open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "manifest"):
            prep.reviewed_pair(self.prepared, self.selection, self.pair_id, Fingerprints())
        self.select(self.doc)
        (self.prepared / self.doc["pairs"][0]["artifact_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            prep.reviewed_pair(self.prepared, self.selection, self.pair_id, Fingerprints())


class X1PairTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.x1 = importlib.import_module("scripts.real_eval.2026-12-16_x1_pair")
        self.path = self.x1.write_fixture(self.root / "fixture")
        self.doc = json.loads(self.path.read_text())

    def read(self, **fields):
        atomic_json(self.path, {**self.doc, **fields})
        return self.x1.read_pair(self.path, Fingerprints())

    def test_preflight_requires_native_8_bit_grayscale_labels(self):
        mask = self.path.parent / self.doc["labels"]["path"]
        self.doc["mask_codes"] = dict(stable=[0], change=[255], ignore=[3, 15])
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                mask.write_bytes(grayscale_mask_png(bits))
                self.assertEqual(mask.read_bytes()[24:26], bytes((bits, 0)))
                self.doc["labels"]["sha256"] = sha256(mask)
                atomic_json(self.path, self.doc)
                out = self.root / f"preflight-{bits}"
                if bits == 8:
                    result = runner.controls(out, synthetic=False, passport=self.path)
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(result["x1"]["positive_pixels"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "8-bit") as error:
                        runner.controls(out, synthetic=False, passport=self.path)
                    self.assertIn(str(mask), str(error.exception))
                    self.assertEqual(json.loads((out / "run.json").read_text())["status"], "failed")
                    self.assertFalse((out / "summary.json").exists())
                self.assertFalse((out / "maps").exists())

    def test_explicit_positive_ignore_and_alpha_on_native_png_grid(self):
        ref = self.path.parent / "a.png"
        with Image.open(ref) as img:
            rgba = np.array(img.convert("RGBA"))
        rgba[4, 15, 3] = 254
        Image.fromarray(rgba).save(ref)
        self.doc["observations"][0]["sha256"] = sha256(ref)
        report, arrays = self.read()
        self.assertEqual(report["positive_pixels"], 3)
        labels = arrays["labels"]
        self.assertEqual(labels.shape, (16, 24))
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(labels[[3, 14, 1, 4], [14, 3, 2, 15]].tolist(), [1, 0, 255, 255])
        self.assertFalse(arrays["support"][4, 15])
        self.assertTrue(arrays["known"][4, 15])
        self.assertNotIn("building_id", report["passport"])
        self.assertIn("a.observed_at", report["unknown_fields"])
        self.assertEqual(report["history"], "not_applicable")
        for code, expected in ((dict(stable=[255], change=[7], ignore=[0]), [0, 1, 255]),
                               (dict(stable=[0], change=[7], ignore=[255]), [255, 1, 0])):
            _, other = self.read(mask_codes=code)
            self.assertEqual(other["labels"][[3, 1, 0], [14, 2, 0]].tolist(), expected)

    def test_axes_order_grid_group_and_unknown_codes_fail_closed(self):
        a, b = self.doc["observations"]
        mask = self.doc["labels"]
        for change in (
                dict(shape_hw=[24, 16]), dict(axes="xy"), dict(geometry="unknown"),
                dict(orientation="later_to_earlier"), dict(group_unit="building"),
                dict(labels=dict(mask, grid="source")), dict(labels=dict(mask, pair_id="other")),
                dict(observations=[a, b, b]), dict(observations=[b, a]),
                dict(observations=[a, dict(b, group_id="other")]),
                dict(observations=[dict(a, observed_at="2020-03-02"), dict(b, observed_at="2020-03-01")]),
                dict(mask_codes=dict(stable=[0], change=[1], ignore=[7])),
                dict(mask_codes=dict(stable=[0], change=[255], ignore=[7, 255])),
                dict(mask_codes=dict(stable=[False], change=[255], ignore=[7])),
                dict(mask_codes=dict(stable=[0], change=[255]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(**change)

    def test_holdout_never_opens_assets_and_duplicate_keys_are_rejected(self):
        with patch.object(self.x1, "safe_path", side_effect=AssertionError("TEST was accessed")):
            with self.assertRaisesRegex(ValueError, "TEST"):
                self.read(split="test")
        self.path.write_text('{"split":"test","split":"train"}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.x1.read_pair(self.path, Fingerprints())

    def test_paths_hashes_and_transposed_label_bytes(self):
        mask = self.doc["labels"]
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.read(labels=dict(mask, path="../escape.png"))
        for path in ("a.png", "b.png", "labels.png"):
            file = self.path.parent / path
            original = file.read_bytes()
            file.write_bytes(original + b"X")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Hash mismatch"):
                self.read()
            file.write_bytes(original)
        file = self.path.parent / "labels.png"
        with Image.open(file) as image:
            transpose = np.array(image).T
        Image.fromarray(transpose).save(file)
        with self.assertRaisesRegex(ValueError, "grid"):
            self.read(labels=dict(mask, sha256=sha256(file)))

    def test_split_evidence_and_exposure_are_separate_from_official_readiness(self):
        path = self.path.parent / "train.txt"
        path.write_text("pair-A")
        split = dict(path=path.name, sha256=sha256(path), split="train")
        for exposure in self.x1.EXPOSURE:
            protocol = dict(self.doc["protocol"], weight_exposure=exposure, official_split=split)
            report, _ = self.read(protocol=protocol)
            self.assertEqual(report["weight_exposure"], exposure)
            self.assertFalse(report["real_run_ready"])
            self.assertIn("protocol.primary_source", report["blockers"])
            self.assertIn("license_unconfirmed", report["blockers"])
            self.assertIsNone(report["official_score"])
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            self.read(protocol=protocol)


class ControlHistoryTests(unittest.TestCase):
    def test_past_preserves_pair_and_excludes_future_and_late_information(self):
        rows = [dict(observation_id=f"t{t}", observed_at=t, available_at=t) for t in range(5)]
        pair = ["t2", "t3"]
        variants = prep.history_inputs(rows[::-1], pair, as_of=3)
        self.assertEqual(variants["pair"], pair)
        self.assertEqual(variants["repeat"], ["t2", "t2", *pair])
        self.assertEqual(variants["chronological"], ["t0", "t1", *pair])
        self.assertEqual(variants["permuted"], ["t1", "t0", *pair])
        self.assertEqual(variants["drop_0"], ["t1", *pair])
        self.assertEqual(variants["drop_1"], ["t0", *pair])
        rows[0]["available_at"] = 4
        short = prep.history_inputs(rows, pair, as_of=3)
        self.assertEqual(short["chronological"], ["t1", *pair])
        self.assertEqual(prep.history_inputs(rows[2:], pair, as_of=4), {"pair": pair})
        self.assertEqual(prep.history_inputs([dict(rows[1], available_at=None), *rows[2:]],
                                             pair, as_of=3), {"pair": pair})
        for past, last, cutoff in ((rows, pair, 2), (rows, pair[::-1], 3),
                                   ([dict(rows[0], group_id="other"), *rows[1:]], pair, 3),
                                   (rows + [rows[1]], pair, 3)):
            with self.assertRaises(ValueError):
                prep.history_inputs(past, last, cutoff)


if __name__ == '__main__':
    unittest.main()
