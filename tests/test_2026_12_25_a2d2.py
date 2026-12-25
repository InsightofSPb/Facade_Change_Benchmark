"""X2.0 audit contracts. All PNGs, label IDs and trip assignments are synthetic."""
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from facade_change.io import read_json, sha256, write_json

audit = importlib.import_module("scripts.real_eval.2026-12-25_a2d2")

CAR1, CAR2 = (242, 56, 22), (20, 94, 236)
BACKGROUND = (0, 0, 0)


def fixture(root):
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3) * 10
    mask = np.array([[CAR1, CAR1, CAR2, CAR2], [CAR1, BACKGROUND, BACKGROUND, CAR2]], np.uint8)
    Image.fromarray(rgb).save(root / "frame.png")
    Image.fromarray(mask).save(root / "labels.png")
    car = dict(kind="class", source_class="Car", transformed_id=21, target="Car", channel=1,
               merge_evidence="Synthetic rule M1 explicitly joins Car 1 and Car 2")
    labels = [dict(car, color="#F23816", source_id=7, designation="1"),
              dict(car, color="#145EEC", source_id=52, designation="2"),
              dict(kind="background", color="#000000", source_id=4, source_class="Background",
                   designation=None, transformed_id=3, target="Background", channel=0)]
    frame = dict(trip_id="T1", frame_id="T1-F1", camera="cam_front_center", split="train",
                 parent_id=None, rgb="frame.png", mask="labels.png")
    table = dict(source="Synthetic X2.0 v1", color_order="RGB", labels=labels)
    write_json(root / "mapping.json", table)
    write_json(root / "trips.json", dict(split_source="Fixture v1", frames=[frame]))
    return rgb, mask


class A2D2AuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rgb, self.mask = fixture(self.root)
        self.mapping = self.root / "mapping.json"
        self.trips = self.root / "trips.json"
        self.out = self.root / "out"
        self.table = read_json(self.mapping)
        self.first = read_json(self.trips)["frames"][0]

    def rows(self, *others):
        write_json(self.trips, dict(split_source="Fixture v1", frames=[self.first, *others]))

    def run_audit(self):
        return audit.audit(self.mapping, self.trips, self.out)

    def cli(self, *, single=True, out=None):
        pair = []
        if single:
            pair = ["--pair", str(self.root / "frame.png"), str(self.root / "labels.png")]
        return subprocess.run(
            [sys.executable, "-s", "-B", "-m", audit.__name__, "--mapping", str(self.mapping),
             "--trips", str(self.trips), *pair, "--out", str(out or self.out)],
            capture_output=True, text=True, timeout=30)

    def test_native_pair_explicit_merge_and_provenance(self):
        # Preserve the exact input bytes even if a different JSON writer produced them.
        with self.mapping.open("ab") as stream:
            stream.write(b"\n")
        before = {str(p): sha256(p) for p in self.root.iterdir()}
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = read_json(self.out / "summary.json")
        self.assertEqual(summary["declared"], dict(colors=3, source_ids=3, source_classes=2,
                                                   max_source_id=52, transformed_ids=2, channels=2))
        split = summary["splits"]["train"]
        self.assertEqual((split["trips"], split["frames"], split["pixels"]), (1, 1, 8))
        self.assertEqual({k: v["pixels"] for k, v in split["by_color"].items()},
                         {"#F23816": 3, "#145EEC": 3, "#000000": 2})
        for label in self.table["labels"]:
            raw = split["by_color"][label["color"]]
            self.assertEqual({k: raw[k] for k in label}, label)
        car, background = split["classes"]
        self.assertEqual((car["target"], car["pixels"], car["trips"], car["frames"]),
                         ("Car", 6, 1, 1))
        self.assertEqual((background["kind"], background["pixels"]), ("background", 2))
        self.assertEqual(split["unmapped"]["pixels"], 0)
        self.assertEqual(read_json(self.out / "unresolved.json"), [])
        self.assertEqual(read_json(self.out / "mapping.json"), self.table)
        self.assertEqual(sha256(self.out / "mapping.json"), sha256(self.mapping))
        self.assertEqual(summary["mapping_sha256"], before[str(self.mapping)])
        self.assertEqual(summary["trips_sha256"], before[str(self.trips)])
        self.assertEqual(summary["historical_reference"]["reported_pairs"], 972)
        self.assertFalse(summary["test_scored"])
        with Image.open(self.out / "overlay.png") as overlay:
            self.assertEqual(overlay.size, (4, 2))
            np.testing.assert_array_equal(np.array(overlay), (self.rgb.astype(int) + self.mask) // 2)
        record = read_json(self.out / "run.json")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["input_sha256"], before)
        self.assertEqual({p: sha256(p) for p in before}, before)
        for name, value in record["artifact_sha256"].items():
            self.assertEqual(value, sha256(self.out / name))
        with self.assertRaises(FileExistsError):
            self.run_audit()
        self.assertEqual(read_json(self.out / "run.json"), record)

    def test_single_pair_rejects_extra_frames_before_media_access(self):
        self.rows(dict(self.first, frame_id="T1-F2", rgb="not-authorized.png"))
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Single pair", result.stderr)
        self.assertEqual(len(read_json(self.out / "run.json")["input_sha256"]), 2)

    def check_trip_run(self, frames, out, expected_code):
        write_json(self.trips, dict(split_source="Fixture v1", frames=frames))
        before = {str(p): sha256(p) for p in self.root.iterdir() if p.is_file()}
        result = self.cli(single=False, out=out)
        self.assertEqual(result.returncode, expected_code, result.stderr)
        self.assertEqual({p: sha256(p) for p in before}, before)
        record = read_json(out / "run.json")
        if expected_code == 1:
            self.assertEqual(record["status"], "failed")
            self.assertIn(record["error"], result.stderr)
            self.assertEqual(list(out.iterdir()), [out / "run.json"])
            metadata = {str(p): before[str(p)] for p in (self.mapping, self.trips)}
            self.assertEqual(record["input_sha256"], metadata)
        else:
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["input_sha256"], before)
        return record

    def test_two_trip_role_and_output_conflicts_then_clean_retry(self):
        Image.fromarray(255 - self.rgb).save(self.root / "val.png")
        # Identical labels in independent mask files are valid across splits.
        Image.fromarray(self.mask).save(self.root / "val-mask.png")
        val = dict(self.first, trip_id="T2", frame_id="T2-F1", split="val", mask="val-mask.png")
        for reverse in (False, True):
            frames = [val, self.first] if reverse else [self.first, val]
            failures = {}
            out = self.root / f"overlay-{reverse}"
            cases = [
                (self.root / f"role-{reverse}", "labels.png",
                 ("role conflict", "T1-F1 mask", "T2-F1 rgb", "labels.png")),
                (out, f"{out.name}/overlay.png",
                 ("Output/input conflict", "T2-F1 rgb", "overlay.png")),
            ]
            for dest, rgb, errors in cases:
                with self.subTest(reverse=reverse, rgb=rgb):
                    val["rgb"] = rgb
                    failed = self.check_trip_run(frames, dest, 1)
                    for part in errors:
                        self.assertIn(part, failed["error"])
                    failures[dest] = failed
            with self.subTest(reverse=reverse, rgb="val.png"):
                val["rgb"] = "val.png"
                retry = self.root / f"clean-{reverse}"
                self.check_trip_run(frames, retry, 0)
                summary = read_json(retry / "summary.json")
                self.assertEqual(summary["overlay_frame_id"], frames[0]["frame_id"])
                for split in ("train", "val"):
                    counts = summary["splits"][split]
                    totals = counts["trips"], counts["frames"], counts["pixels"]
                    self.assertEqual(totals, (1, 1, 8))
                    self.assertEqual({c["target"]: c["pixels"] for c in counts["classes"]},
                                     {"Car": 6, "Background": 2})
                for path, failed in failures.items():
                    self.assertEqual(read_json(path / "run.json"), failed)

    def test_same_frame_rgb_and_mask_symlink(self):
        (self.root / "alias.png").symlink_to("labels.png")
        self.first["rgb"] = "alias.png"
        self.rows()
        with self.assertRaisesRegex(ValueError, "role conflict.*T1-F1 rgb.*T1-F1 mask"):
            self.run_audit()

    def test_mask_hard_link_cannot_cross_splits(self):
        Image.fromarray(255 - self.rgb).save(self.root / "val.png")
        os.link(self.root / "labels.png", self.root / "alias.png")
        self.rows(dict(self.first, trip_id="T2", frame_id="T2-F1", split="val",
                       rgb="val.png", mask="alias.png"))
        with self.assertRaisesRegex(ValueError, "Mask path reused across splits"):
            self.run_audit()

    def test_crop_mask_hard_link_cannot_be_a_camera(self):
        Image.fromarray(self.rgb[:, :2]).save(self.root / "crop.png")
        Image.fromarray(self.mask[:, :2]).save(self.root / "crop-mask.png")
        Image.fromarray(self.mask[:, :2]).save(self.root / "val-mask.png")
        os.link(self.root / "crop-mask.png", self.root / "alias.png")
        crop = dict(self.first, frame_id="crop", parent_id="T1-F1", crop_xywh=[0, 0, 2, 2],
                    rgb="crop.png", mask="crop-mask.png")
        val = dict(self.first, trip_id="T2", frame_id="T2-F1", split="val",
                   rgb="alias.png", mask="val-mask.png")
        self.rows(crop, val)
        with self.assertRaisesRegex(ValueError, "role conflict") as error:
            self.run_audit()
        for part in ("crop mask", "crop-mask.png", "T2-F1 rgb", "alias.png"):
            self.assertIn(part, str(error.exception))
        self.assertFalse((self.out / "overlay.png").exists())

    def test_crop_mask_under_output_symlink_and_output_itself(self):
        (self.root / "alias").symlink_to(self.out, target_is_directory=True)
        self.rows(dict(self.first, frame_id="crop", parent_id="T1-F1", crop_xywh=[0, 0, 2, 2],
                       mask="alias/nested/labels.png"))
        with self.assertRaisesRegex(ValueError, "Output/input conflict.*crop mask"):
            self.run_audit()
        self.assertFalse((self.out / "overlay.png").exists())
        self.first["rgb"] = "fresh"
        self.rows()
        with self.assertRaisesRegex(ValueError, "Output/input conflict.*T1-F1 rgb"):
            audit.audit(self.mapping, self.trips, self.root / "fresh")

    def test_metadata_cannot_come_from_output(self):
        for key in ("mapping", "trips"):
            dest = self.root / key
            with self.subTest(key=key):
                paths = dict(mapping=self.mapping, trips=self.trips, out=dest)
                paths[key] = dest / "run.json"
                with self.assertRaisesRegex(ValueError, "Output/input conflict"):
                    audit.audit(**paths)
                record = read_json(dest / "run.json")
                self.assertEqual(record["status"], "failed")
                self.assertNotIn(str(dest / "run.json"), record["input_sha256"])

    def test_stale_pair_digest_fails_closed(self):
        self.first["mask_sha256"] = sha256(self.root / "frame.png")
        self.rows()
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            self.run_audit()

    def test_unknown_is_visible_and_never_background(self):
        self.mask[0, 0] = (1, 2, 3)
        Image.fromarray(self.mask).save(self.root / "labels.png")
        result = self.cli()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(read_json(self.out / "run.json")["status"], "unresolved")
        split = read_json(self.out / "summary.json")["splits"]["train"]
        self.assertEqual([r["pixels"] for r in split["classes"]], [5, 2])
        self.assertEqual(split["unmapped"]["pixels"], 1)
        self.assertEqual(split["by_color"]["#010203"]["kind"], "unmapped")
        issue, = read_json(self.out / "unresolved.json")
        self.assertEqual((issue["frame_id"], issue["color"], issue["pixels"]), ("T1-F1", "#010203", 1))

    def test_ignored_and_withheld_keep_distinct_source_identity(self):
        first, second, _ = self.table["labels"]
        first.update(kind="ignored", transformed_id=None, target=None, channel=None)
        second.update(kind="withheld", channel=None)
        write_json(self.mapping, self.table)
        split = self.run_audit()["splits"]["train"]
        self.assertEqual([(r["kind"], r["channel"], r["pixels"]) for r in split["classes"]],
                         [("ignored", None, 3), ("withheld", None, 3), ("background", 0, 2)])
        self.assertEqual(split["unmapped"]["pixels"], 0)

    def test_reject_ambiguous_mappings(self):
        for i, change in enumerate((dict(merge_evidence=""), dict(color="#f23816"), dict(source_id=7),
                                    dict(channel=0), dict(designation="1"), dict(transformed_id=22))):
            with self.subTest(change=change):
                table = read_json(self.mapping)
                table["labels"][1].update(change)
                path = self.root / f"bad-{i}.json"
                write_json(path, table)
                with self.assertRaises(ValueError):
                    audit.audit(path, self.trips, self.root / f"out-{i}")
        self.table["color_order"] = "BGR"
        write_json(self.mapping, self.table)
        with self.assertRaisesRegex(ValueError, "RGB"):
            self.run_audit()

    def test_dimensions_fail_and_fresh_retry(self):
        Image.fromarray(self.mask[:, :3]).save(self.root / "labels.png")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.run_audit()
        failed = read_json(self.out / "run.json")
        self.assertEqual(failed["status"], "failed")
        Image.fromarray(self.mask).save(self.root / "labels.png")
        retry = audit.audit(self.mapping, self.trips, self.root / "fresh")
        self.assertEqual(retry["status"], "completed")
        self.assertEqual(read_json(self.out / "run.json"), failed)

    def test_no_palette_conversion(self):
        Image.fromarray(self.mask).convert("P").save(self.root / "labels.png")
        with self.assertRaisesRegex(ValueError, "RGB PNG"):
            self.run_audit()

    def test_non_front_camera_refused(self):
        self.first["camera"] = "cam_front_left"
        self.rows()
        with self.assertRaisesRegex(ValueError, "cam_front_center"):
            self.run_audit()

    def test_one_trip_split_twice(self):
        self.rows(dict(self.first, frame_id="T1-F2", split="val"))
        with self.assertRaisesRegex(ValueError, "Trip in multiple splits"):
            self.run_audit()

    def test_duplicate_frame_id_across_trips(self):
        self.rows(dict(self.first, trip_id="T2", split="val"))
        with self.assertRaisesRegex(ValueError, "Duplicate frame_id"):
            self.run_audit()

    def test_class_support_counts_distinct_trips_and_frames(self):
        extra = []
        for i, trip in enumerate(("T1", "T2"), 1):
            image, mask = f"rgb-{i}.png", f"mask-{i}.png"
            Image.fromarray(self.rgb + i).save(self.root / image)
            labels = self.mask.copy()
            if trip == "T2":
                labels[:] = BACKGROUND
            Image.fromarray(labels).save(self.root / mask)
            extra.append(dict(self.first, trip_id=trip, frame_id=f"{trip}-F2", rgb=image, mask=mask))
        self.rows(*extra)
        split = self.run_audit()["splits"]["train"]
        self.assertEqual((split["trips"], split["frames"], split["pixels"]), (2, 3, 24))
        self.assertEqual([(r["trips"], r["frames"], r["pixels"]) for r in split["classes"]],
                         [(1, 2, 12), (2, 3, 12)])

    def test_repacked_rgb_in_other_split(self):
        Image.fromarray(self.rgb).save(self.root / "other.png", compress_level=0)
        self.assertNotEqual(sha256(self.root / "frame.png"), sha256(self.root / "other.png"))
        self.rows(dict(self.first, trip_id="T2", split="val", frame_id="T2-F1", rgb="other.png"))
        with self.assertRaisesRegex(ValueError, "Duplicate RGB pixels"):
            self.run_audit()

    def test_derivative_cannot_move_to_another_trip_or_split(self):
        self.rows(dict(self.first, frame_id="crop", parent_id="T1-F1", trip_id="T2",
                       split="val", crop_xywh=[0, 0, 2, 2]))
        with self.assertRaisesRegex(ValueError, "Derivative crosses"):
            self.run_audit()

    def test_crop_and_original_are_not_double_counted(self):
        Image.fromarray(self.rgb[:, :2]).save(self.root / "crop.png")
        Image.fromarray(self.mask[:, :2]).save(self.root / "crop-mask.png")
        Image.fromarray(255 - self.rgb).save(self.root / "val.png")
        Image.fromarray(self.mask[:, ::-1]).save(self.root / "val-mask.png")
        crop = dict(self.first, frame_id="crop", parent_id="T1-F1", crop_xywh=[0, 0, 2, 2],
                    rgb="crop.png", mask="crop-mask.png")
        other = dict(self.first, trip_id="T2", split="val", frame_id="T2-F1",
                     rgb="val.png", mask="val-mask.png")
        self.rows(crop, other)
        splits = self.run_audit()["splits"]
        for split in ("train", "val"):
            self.assertEqual((splits[split]["frames"], splits[split]["pixels"]), (1, 8))
            self.assertEqual(splits[split]["classes"][0]["pixels"], 6)
        self.assertEqual(splits["train"]["crops"], 1)
        self.assertEqual(len(read_json(self.out / "inventory.json")), 3)
        crop["crop_xywh"][0] = 2
        self.rows(crop)
        with self.assertRaisesRegex(ValueError, "differs from parent"):
            audit.audit(self.mapping, self.trips, self.root / "wrong-crop")
