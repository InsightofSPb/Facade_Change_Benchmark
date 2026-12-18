"""GEO-001 contracts on procedural polygons, without real locations or media."""
import copy
import importlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from facade_change.history_features import digest
from facade_change.io import read_json, sha256, write_json

geo = importlib.import_module("facade_change.2026-12-17_geo_import")


def box(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]


def polygon(*rings):
    return {"type": "Polygon", "coordinates": list(rings)}


def building(number, geometry, **extra):
    props = {"osm_type": "way", "osm_id": number, "role": "building", **extra}
    return {"type": "Feature", "properties": props, "geometry": geometry}


def inventory(*features, area=None, owners=None):
    return geo.inventory({"type": "FeatureCollection", "features": list(features)},
                         area or polygon(box(0, 0, 10, 10)), owners or {})


class GeometryTests(unittest.TestCase):
    def test_crossing_without_interior_vertex_boundary_contact_and_hole(self):
        area = polygon(box(0, 0, 10, 10), box(3, 3, 4, 4)[::-1])
        registry, rows, counts = inventory(
            building(1, polygon(box(-1, 1, 12, 1))),  # Only the edges cross.
            building(2, polygon(box(10, 2, 1, 1))),  # Shared outer edge.
            building(3, polygon(box(4, 4, 1, 1))),   # Wholly inside the hole.
            building(4, polygon(box(3, 4, 1, 1))),   # Shared inner edge.
            building(5, polygon(box(10, 10, 1, 1))),  # Vertex contact.
            building(6, polygon(box(-1, -1, 12, 12))),  # Contains the study area.
            area=area)
        self.assertEqual([b["registry_id"] for b in registry],
                         [f"osm/way/{i}" for i in (1, 2, 4, 5, 6)])
        self.assertEqual(rows[2]["disposition"], "outside")
        self.assertEqual(counts["dispositions"]["outside"], 1)

    def test_concave_area_bbox_and_building_courtyard_do_not_count(self):
        area = polygon([[0, 0], [9, 0], [9, 1], [1, 1], [1, 9], [0, 9], [0, 0]])
        _, rows, _ = inventory(building(1, polygon(box(3, 3, 1, 1))), area=area)
        self.assertEqual(rows[0]["disposition"], "outside")
        shell = polygon(box(0, 0, 10, 10), box(1, 1, 8, 8))
        registry, _, _ = inventory(building(1, shell), building(2, polygon(box(4, 4, 1, 1))),
                                   area=polygon(box(3, 3, 4, 4)))
        self.assertEqual([r["registry_id"] for r in registry], ["osm/way/2"])

    def test_multipolygon_one_component_hits_and_all_rings_are_kept(self):
        parts = [[box(11, 1, 6, 6), box(12, 2, 4, 4)], [box(1, 1, 1, 1)]]
        shape = {"type": "MultiPolygon", "coordinates": parts}
        registry, _, _ = inventory(building(1, shape))
        self.assertEqual(registry[0]["geometry"], shape)

    def test_member_filling_a_courtyard_does_not_expand_the_parent(self):
        outer = box(0, 0, 10, 10)
        relation = building(1, polygon(outer, box(1, 1, 8, 8)), osm_type="relation")
        member = building(1, polygon(outer), role="member", parent="relation/1")
        part = building(2, polygon(box(1, 1, 1, 1)), role="part", parent="way/1")
        registry, rows, counts = inventory(member, part, relation, area=polygon(box(2, 2, 4, 4)))
        self.assertEqual(registry, [])
        self.assertEqual(counts["dispositions"]["outside"], 1)
        self.assertTrue(all(row["root_id"] == "relation/1" for row in rows))
        self.assertTrue(all(row["registry_id"] is None for row in rows))

    def test_reject_invalid_geometry_even_for_an_unresolved_part(self):
        shell = box(0, 0, 5, 5)
        for shape in (
                None, {"type": "Point", "coordinates": [1, 2]}, polygon(),
                polygon(shell[:-1]), polygon([[0, 0], [1, 1], [2, 2], [0, 0]]),
                polygon([[0, 0], [2, 2], [0, 2], [2, 0], [0, 0]]),
                polygon([[0, 0], [3, 0], [2, 0], [1, 3], [0, 0]]),
                polygon(box(True, 1, 1, 1)), polygon(box(1, 90, 1, 1)),
                polygon(box(0.00000001, 0, 1, 1)), polygon(box(-179, 0, 358, 1)),
                polygon(shell, box(4, 4, 2, 2)), polygon(shell, box(8, 8, 1, 1)),
                polygon(shell, box(1, 1, 3, 3), box(2, 2, 1, 1)),
                {"type": "MultiPolygon", "coordinates": []},
                {"type": "MultiPolygon", "coordinates": [[shell], [box(3, 3, 4, 4)]]}):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "way/1"):
                inventory(building(1, shape, role="part"))
        with self.assertRaises(ValueError):
            inventory(area={"type": "MultiPolygon", "coordinates": [[shell]]})


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.first = building(1, polygon(box(1, 1, 2, 2)), addresses=["Shared 1"])
        self.second = building(2, polygon(box(4, 1, 1, 1)), addresses=["Shared 1"])
        self.link = {"building_id": "Case_42", "metadata_status": "reviewed",
                     "reviewer": "fixture", "match_basis": "footprint_review",
                     "evidence": "synthetic outline comparison"}

    def test_shared_address_separate_roots_and_unresolved_parts(self):
        orphan = building(3, self.first["geometry"], role="part")
        dangling = building(4, self.first["geometry"], role="part", parent="way/999")
        registry, rows, counts = inventory(self.first, self.second, orphan, dangling)
        self.assertEqual([r["registry_id"] for r in registry], ["osm/way/1", "osm/way/2"])
        self.assertEqual(counts["unresolved_parts"], 2)
        self.assertEqual(counts["dispositions"]["unresolved"], 2)
        self.assertTrue(all(a["registry_id"] is None for a in rows[2:]))
        self.assertTrue(all(r["building_id"] is None for r in registry))

    def test_identical_repeat_is_accounted_and_conflict_is_rejected(self):
        registry, rows, counts = inventory(self.first, copy.deepcopy(self.first))
        self.assertEqual((len(registry), len(rows)), (1, 2))
        self.assertEqual(counts["dispositions"]["duplicate"], 1)
        self.second["properties"]["osm_id"] = 1
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            inventory(self.first, self.second)

    def test_split_is_read_only_and_pending_id_is_not_promoted(self):
        owners = {"Case_42": "val"}
        self.first["properties"]["project_link"] = self.link
        self.second["properties"]["project_link"] = {
            "building_id": "Proposal", "metadata_status": "pending"}
        registry, _, _ = inventory(self.first, self.second, owners=owners)
        self.assertEqual((registry[0]["building_id"], registry[0]["split"]), ("Case_42", "val"))
        self.assertEqual(registry[1]["link_status"], "pending")
        self.assertIsNone(registry[1]["building_id"])
        self.assertIsNone(registry[1]["split"])
        self.assertEqual(owners, {"Case_42": "val"})
        with self.assertRaisesRegex(ValueError, "Missing reviewed split"):
            inventory(self.first)
        invalid = (("reviewer", ""), ("match_basis", "address"), ("match_basis", "point"))
        for field, value in invalid:
            self.first["properties"]["project_link"] = {**self.link, field: value}
            with self.assertRaisesRegex(ValueError, "Reviewed identity"):
                inventory(self.first, owners=owners)

    def test_ambiguity_in_both_directions_cannot_merge_or_assign(self):
        owners = {"Case_42": "val", "Another": "train"}
        for obj in (self.first, self.second):
            obj["properties"]["project_link"] = self.link
        registry, _, counts = inventory(self.first, self.second, owners=owners)
        self.assertEqual((len(registry), counts["links"]["ambiguous"]), (2, 2))
        self.assertTrue(all(r["building_id"] is None and r["split"] is None for r in registry))
        part = building(3, self.first["geometry"], role="part", parent="way/1",
                        project_link={**self.link, "building_id": "Another"})
        registry, rows, _ = inventory(self.first, part, owners=owners)
        self.assertEqual(registry[0]["link_status"], "ambiguous")
        self.assertIsNone(registry[0]["building_id"])
        self.assertEqual(rows[1]["properties"]["project_link"]["building_id"], "Another")

    def test_unknown_unavailable_and_completed_empty_search(self):
        self.second["properties"]["search_status"] = "searched_no_matches"
        for status in ("not_searched", "source_unavailable", "searched_no_matches",
                       "searched_with_matches"):
            self.first["properties"]["search_status"] = status
            _, _, counts = inventory(self.first, self.second)
            self.assertEqual(counts["photo_coverage"]["denominator"], 2)
            expected = {"searched_no_matches": 0, "searched_with_matches": 0.5}.get(status)
            self.assertEqual(counts["photo_coverage"]["fraction"], expected)
            self.assertGreater(counts["search_status"][status], 0)
        self.assertIsNone(inventory()[2]["photo_coverage"]["fraction"])

    def test_source_profile_rejects_guessing(self):
        for field, value in (("osm_id", True), ("osm_type", "node"), ("role", "outline"),
                             ("search_status", "unknown"), ("addresses", "Shared 1"),
                             ("building_id", "Guess"), ("split", "train")):
            bad = copy.deepcopy(self.first)
            bad["properties"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                inventory(bad)

    def test_reject_unreviewed_or_unknown_split(self):
        valid = {"mode": "reviewed", "development_only": False,
                 "building_assignments": {"Case_42": "val"}}
        for change in ({"mode": "dev"}, {"development_only": True},
                       {"building_assignments": {"Case_42": "new"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                geo._assignments({**valid, **change})


class LocalImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = {k: self.root / k for k in ("buildings", "area", "snapshot")}
        geo._example(self.paths)

    def update_snapshot(self, **changes):
        metadata = read_json(self.paths["snapshot"])
        metadata.update(changes)
        write_json(self.paths["snapshot"], metadata)

    def test_example_reconciles_and_is_stable_without_heritage(self):
        first, second = self.root / "original", self.root / "shuffled"
        summary = geo.run(first, self.paths)
        records = read_json(first / "registry.json")
        self.assertEqual([b["registry_id"] for b in records],
                         ["osm/relation/10", "osm/way/11", "osm/way/12"])
        self.assertEqual(records[0]["source_ids"], ["relation/10", "way/10", "way/14"])
        self.assertEqual(records[0]["addresses"], ["First St 1", "Second St 2"])
        self.assertEqual(len(records[0]["geometry"]["coordinates"]), 2)
        self.assertEqual(records[0]["kgiop_ids"], ["synthetic-1"])
        self.assertEqual(records[1]["addresses"], [])
        self.assertEqual(records[2]["search_status"], "not_searched")
        self.assertEqual(summary["addressless_buildings"], 1)
        self.assertEqual(summary["eligible_buildings"], 3)
        self.assertEqual(summary["raw_objects"], 6)
        self.assertEqual(summary["dispositions"], {"included": 3, "duplicate": 1, "outside": 1,
                                                   "linked_part": 1, "unresolved": 0})
        self.assertEqual(summary["photo_coverage"]["denominator"], 3)
        self.assertIsNone(summary["photo_coverage"]["fraction"])
        rows = read_json(first / "accounting.json")
        self.assertEqual(len(rows), summary["raw_objects"])
        self.assertEqual([a["source_id"] for a in rows if a["registry_id"] is None], ["way/13"])
        self.assertEqual([a["source_id"] for a in rows if a["registry_id"] == "osm/relation/10"],
                         records[0]["source_ids"])

        data = read_json(self.paths["buildings"])
        random.Random(17).shuffle(data["features"])
        write_json(self.paths["buildings"], data)
        changed = sha256(self.paths["buildings"])
        self.assertNotEqual(changed, sha256(first / "inputs/buildings.geojson"))
        self.update_snapshot(buildings_sha256=changed)
        self.assertEqual(geo.run(second, self.paths, kgiop=False), summary)
        self.assertEqual(read_json(second / "registry.json"),
                         [{**r, "kgiop_ids": None} for r in records])

    def test_frozen_split_hashes_terminal_status_and_no_overwrite(self):
        self.paths["split"] = self.root / "split.json"
        write_json(self.paths["split"], {"mode": "reviewed", "development_only": False,
                                          "building_assignments": {"Case_42": "val"}})
        export = read_json(self.paths["buildings"])
        export["features"][1]["properties"]["project_link"] = {
            "metadata_status": "reviewed", "building_id": "Case_42", "reviewer": "fixture",
            "match_basis": "documented_identity", "evidence": "synthetic plan A"}
        write_json(self.paths["buildings"], export)
        self.update_snapshot(split_sha256=sha256(self.paths["split"]),
                             buildings_sha256=sha256(self.paths["buildings"]))
        out = self.root / "linked"
        original = {k: sha256(p) for k, p in self.paths.items()}
        geo.run(out, self.paths)
        first = read_json(out / "registry.json")[0]
        self.assertEqual((first["building_id"], first["split"]), ("Case_42", "val"))
        self.assertEqual(original, {k: sha256(p) for k, p in self.paths.items()})
        record = read_json(out / "run.json")
        self.assertEqual(record["input_sha256"], original)
        self.assertEqual(record["config_sha256"], digest(read_json(out / "request.json")))
        self.assertEqual(record["config"]["inclusion_rule"], geo.geo.RULE)
        self.assertEqual(record["status"], "completed")
        for name, expected in record["artifact_sha256"].items():
            self.assertEqual(sha256(out / name), expected)
        with self.assertRaises(FileExistsError):
            geo.run(out, self.paths)
        self.assertEqual(record, read_json(out / "run.json"))
        self.paths["split"].write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "split_sha256"):
            geo.run(self.root / "tampered", self.paths)

    def test_bad_input_keeps_failed_run_and_original_bytes(self):
        for field, value in (("area_sha256", "0" * 64), ("coordinate_order", "lat,lon"),
                             ("snapshot_date", "2026-02-30"), ("source", "unknown")):
            out = self.root / field
            geo._example(self.paths)
            self.update_snapshot(**{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                geo.run(out, self.paths)
            record = read_json(out / "run.json")
            self.assertEqual(record["status"], "failed")
            self.assertEqual(sha256(out / "inputs/snapshot.json"), sha256(self.paths["snapshot"]))
            self.assertFalse((out / "registry.json").exists())
            events = (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(events[-1])["event_type"], "failed")

    def test_strict_json(self):
        for i, raw in enumerate((b'{"source":1,"source":2}', b'{"number":NaN}')):
            self.paths["snapshot"].write_bytes(raw)
            with self.assertRaises(ValueError):
                geo.run(self.root / f"invalid-{i}", self.paths)


if __name__ == "__main__":
    unittest.main()
