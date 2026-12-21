"""GEO-001 contracts on procedural polygons, without real locations or media."""
import copy
import importlib
import io
import json
import random
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from facade_change.history_features import digest
from facade_change.io import read_json, sha256, write_json

geo = importlib.import_module("facade_change.2026-12-17_geo_import")
prepare = importlib.import_module("facade_change.2026-12-18_geo_prepare")
commons = importlib.import_module("facade_change.2026-12-18_geo_commons")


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


def _osm_way(root, number, refs, tags=None):
    way = ET.SubElement(root, "way", id=str(number))
    for ref in refs:
        ET.SubElement(way, "nd", ref=str(ref))
    for k, v in (tags or {}).items():
        ET.SubElement(way, "tag", k=k, v=v)
    return way


def _osm_relation(root, number, kind, members):
    rel = ET.SubElement(root, "relation", id=str(number))
    ET.SubElement(rel, "tag", k="type", v=kind)
    ET.SubElement(rel, "tag", k="building", v="yes")
    for role, ref in members:
        ET.SubElement(rel, "member", type="way", ref=str(ref), role=role)
    return rel


def _district():
    root = ET.Element("osm", version="0.6")
    for start, x, y, size in ((10, 1, 1, 6), (20, 2, 2, 4), (30, 3, 3, 1),
                              (40, 8, 1, 1), (50, 11, 1, 1), (60, 1, 1, 1)):
        for i, (lon, lat) in enumerate(box(x, y, size, size)[:-1], start):
            ET.SubElement(root, "node", id=str(i), lon=str(lon / 1000), lat=str(lat / 1000))
    _osm_way(root, 10, [10, 11, 12, 13, 10],
             {"building": "yes", "addr:street": "Second St", "addr:housenumber": "2"})
    _osm_way(root, 20, [20, 21, 22])
    _osm_way(root, 21, [20, 23, 22])
    _osm_way(root, 11, [30, 31, 32, 33, 30], {"building": "yes"})
    _osm_way(root, 12, [40, 41, 42, 43, 40], {"building": "yes", "addr:full": "First St 3"})
    _osm_way(root, 13, [50, 51, 52, 53, 50], {"building": "yes"})
    _osm_way(root, 14, [60, 61, 62, 63, 60], {"building:part": "yes"})
    corner = _osm_relation(root, 10, "multipolygon", [("outer", 10), ("inner", 21), ("inner", 20)])
    ET.SubElement(corner, "tag", k="addr:full", v="First St 1")
    ET.SubElement(corner, "tag", k="ref:kgiop", v="synthetic-1")
    _osm_relation(root, 90, "building", [("outline", 10), ("part", 14)])
    return root


def _area(x=0, y=0, size=10):
    return polygon([[a / 1000, b / 1000] for a, b in box(x, y, size, size)])


def _district_with_untagged_outer(second_id=None):
    root = _district()
    root.remove(root.find("relation[@id='90']"))
    root.remove(root.find("way[@id='14']"))
    outer = root.find("way[@id='10']")
    for tag in outer.findall("tag"):
        outer.remove(tag)
    if second_id is not None:
        other = copy.deepcopy(root.find("relation[@id='10']"))
        other.set("id", str(second_id))
        root.append(other)
    return root


def _adjacent(tag_on):
    root = ET.Element("osm", version="0.6")
    points = [(1, 1), (3, 1), (3, 4), (1, 4), (5, 1), (5, 4)]
    for i, (x, y) in enumerate(points, 1):
        ET.SubElement(root, "node", id=str(i), lon=str(x / 1000), lat=str(y / 1000))
    tags = {"addr:full": "Boundary St 9", "ref:kgiop": "synthetic-shared"}
    for key, chain in ((101, [2, 1, 4, 3]), (102, [2, 3]), (103, [3, 6, 5, 2])):
        _osm_way(root, key, chain, tags if key == tag_on else {})
    for number, side in ((11, 101), (12, 103)):
        _osm_relation(root, number, "multipolygon", [("outer", side), ("outer", 102)])
    return root


class PreparationTests(unittest.TestCase):
    def setUp(self):
        for name in ("socket.getaddrinfo", "socket.socket.connect", "socket.create_connection",
                     "http.client.HTTPSConnection.request", "socket.socket.sendto"):
            guard = patch(name, side_effect=AssertionError("External request in offline test"))
            guard.start()
            self.addCleanup(guard.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.area = self.root / "district.geojson"
        self.osm = self.root / "district.osm"
        write_json(self.area, _area())
        self.osm.write_bytes(ET.tostring(_district()))

    def prepare(self, name, **options):
        out = self.root / name
        before = (self.osm.read_bytes(), self.area.read_bytes())
        try:
            with redirect_stdout(io.StringIO()):
                prepare.run(out, self.osm, self.area, "2026-12-17", "local-test", **options)
        finally:
            self.assertEqual((self.osm.read_bytes(), self.area.read_bytes()), before)
        return out

    def register(self, name, kgiop=True):
        folder = self.prepare(name)
        sources = {"buildings": folder / "buildings.geojson", "area": folder / "area.geojson",
                   "snapshot": folder / "snapshot.json"}
        out = self.root / (name + "-registry")
        with redirect_stdout(io.StringIO()):
            geo.run(out, sources, kgiop=kgiop)
        for path in sources.values():
            self.assertEqual(path.read_bytes(), (out / "inputs" / path.name).read_bytes())
        return out

    def plan(self, register):
        plan = register.with_name(register.name + "-plan")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                patch.object(commons, "Capture", side_effect=AssertionError("No HTTP")):
            commons.main(["--registry-run", str(register), "--as-of", "2026-12-19T00:00:00Z",
                          "--out", str(plan)])
        summary = read_json(plan / "summary.json")
        self.assertEqual(summary["requests"], 0)
        self.assertIsNone(summary["verified_photo_coverage"])
        return plan

    def test_export_to_registry_to_offline_plan(self):
        register = self.register("prepared")
        prepared = self.root / "prepared"
        audit = read_json(prepared / "audit.json")
        self.assertEqual(audit["fragments"], ["way/20", "way/21"])
        self.assertIn("node/10", audit["way_nodes"]["way/10"])
        self.assertEqual(audit["unused"], [])
        mp = audit["relations"]["relation/10"]
        self.assertEqual(mp["type"], "multipolygon")
        self.assertIn({"ref": "way/10", "role": "outer"}, mp["members"])
        group = audit["relations"]["relation/90"]
        self.assertEqual(group["type"], "building")
        self.assertIn({"ref": "way/14", "role": "part"}, group["members"])
        self.assertEqual(audit["part_parents"], {"way/14": ["way/10"]})
        self.assertEqual(audit["unresolved"], [])
        self.assertEqual(read_json(prepared / "snapshot.json"), {
            "source": "OpenStreetMap", "snapshot_date": "2026-12-17",
            "coordinate_order": "lon,lat",
            "area_sha256": sha256(prepared / "area.geojson"),
            "buildings_sha256": sha256(prepared / "buildings.geojson")})
        run = read_json(prepared / "run.json")
        self.assertEqual(run["config"]["source_ref"], "local-test")
        self.assertEqual(run["config_sha256"], digest(read_json(prepared / "request.json")))
        self.assertEqual(run["input_sha256"], {"osm": sha256(self.osm), "area": sha256(self.area)})
        self.assertEqual(run["environment"]["source_sha256"][Path(prepare.__file__).name],
                         sha256(prepare.__file__))

        records = read_json(register / "registry.json")
        self.assertEqual([b["registry_id"] for b in records],
                         ["osm/relation/10", "osm/way/11", "osm/way/12"])
        self.assertEqual(records[0]["source_ids"], ["relation/10", "way/10", "way/14"])
        self.assertEqual([b["addresses"] for b in records],
                         [["First St 1", "Second St 2"], [], ["First St 3"]])
        self.assertEqual(records[0]["kgiop_ids"], ["synthetic-1"])
        self.assertEqual(records[0]["geometry"], polygon(_area(1, 1, 6)["coordinates"][0],
                                                        _area(2, 2, 4)["coordinates"][0][::-1]))
        accounting = {r["source_id"]: r for r in read_json(register / "accounting.json")}
        self.assertEqual(accounting["way/10"]["properties"]["parent"], "relation/10")
        self.assertEqual(accounting["way/14"]["properties"]["parent"], "way/10")
        self.assertEqual(accounting["way/14"]["root_id"], "relation/10")
        self.assertEqual(accounting["way/13"]["disposition"], "outside")
        summary = read_json(register / "summary.json")
        self.assertEqual(summary["raw_objects"], 6)
        self.assertEqual(summary["dispositions"], {"included": 3, "duplicate": 1, "outside": 1,
                                                   "linked_part": 1, "unresolved": 0})
        self.assertEqual(summary["photo_coverage"]["denominator"], 3)
        self.assertIsNone(summary["photo_coverage"]["fraction"])

        self.assertEqual(sha256(register / "registry.json"),
                         "257730df1fa8c6acaa46a4762c3aec91074180244afb40b3d5d6a3b39052d304")
        plan = self.plan(register)
        contract = read_json(plan / "experiment_contract.json")
        self.assertEqual(contract["mode"], "plan")
        self.assertEqual(contract["parent"]["registry_sha256"], sha256(register / "registry.json"))
        self.assertEqual(contract["parent"]["run_sha256"], sha256(register / "run.json"))
        self.assertFalse(contract["parent"]["synthetic"])
        self.assertEqual(read_json(plan / "responses.json"), [])
        self.assertEqual(read_json(plan / "candidates.json"), [])
        queries = read_json(plan / "query_log.json")
        self.assertEqual(len(queries), 6)
        self.assertTrue(all(q["outcome"] == "not_attempted" for q in queries))
        planned = read_json(plan / "summary.json")
        self.assertEqual(planned["buildings"], 3)
        self.assertEqual(planned["commons_status"]["not_searched"], 3)
        self.assertIsNone(planned["discovery_fraction"])
        for row in read_json(plan / "buildings.json"):
            self.assertEqual(row["links"], [])
            self.assertEqual(row["search_status"], "not_searched")
            self.assertEqual(row["link_status"], "unlinked")
            self.assertIsNone(row["building_id"])
            self.assertIsNone(row["split"])
        for folder in (prepared, register, plan):
            record = read_json(folder / "run.json")
            self.assertEqual(record["status"], "completed")
            events = (folder / "events.jsonl").read_bytes().splitlines()
            self.assertEqual(json.loads(events[-1])["event_type"], "completed")
            for filename, expected in record["artifact_sha256"].items():
                self.assertEqual(sha256(folder / filename), expected)

    def test_single_and_repeated_root_keep_registry_and_plan_denominators(self):
        for name, second_id in (("single", None), ("same_id", 10)):
            with self.subTest(name=name):
                self.osm.write_bytes(ET.tostring(_district_with_untagged_outer(second_id)))
                register = self.register(name)
                audit = read_json(self.root / name / "audit.json")
                self.assertEqual(audit["repeats"], {"relation/10": 1} if second_id else {})
                rows = read_json(register / "registry.json")
                self.assertEqual([r["registry_id"] for r in rows],
                                 ["osm/relation/10", "osm/way/11", "osm/way/12"])
                summary = read_json(register / "summary.json")
                self.assertEqual(summary["photo_coverage"]["denominator"], 3)
                plan = read_json(self.plan(register) / "summary.json")
                self.assertEqual((plan["buildings"], plan["queries"]), (3, 5))

    def test_same_outer_with_different_inner_ways_keeps_distinct_roots(self):
        for name, nodes in (("same_shape", [20, 21, 22, 23, 20]),
                            ("different_hole", [30, 31, 32, 33, 30])):
            with self.subTest(name=name):
                root = _district_with_untagged_outer(110)
                other = root.find("relation[@id='110']")
                for member in other.findall("member[@role='inner']"):
                    other.remove(member)
                _osm_way(root, 22, nodes)
                ET.SubElement(other, "member", type="way", role="inner", ref="22")
                self.osm.write_bytes(ET.tostring(root))
                rows = read_json(self.register(name) / "registry.json")
                self.assertEqual([r["registry_id"] for r in rows],
                                 ["osm/relation/10", "osm/relation/110",
                                  "osm/way/11", "osm/way/12"])
                self.assertEqual(rows[0]["geometry"] == rows[1]["geometry"], name == "same_shape")

    def test_explicit_part_can_share_complete_membership_with_its_root(self):
        root = _district_with_untagged_outer(110)
        group = _osm_relation(root, 90, "building", [("outline", 10), ("part", 110)])
        for member in group.findall("member"):
            member.set("type", "relation")
        self.osm.write_bytes(ET.tostring(root))
        register = self.register("linked")
        rows = read_json(register / "registry.json")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["source_ids"], ["relation/10", "relation/110"])
        summary = read_json(register / "summary.json")
        self.assertEqual(summary["dispositions"]["linked_part"], 1)

    def test_shared_outer_tags_do_not_create_address_or_heritage_links(self):
        ids = ["osm/relation/11", "osm/relation/12"]
        for name, tag_on in (("bare", None), ("west", 101), ("shared", 102)):
            with self.subTest(tag_on=tag_on):
                self.osm.write_bytes(ET.tostring(_adjacent(tag_on)))
                register = self.register(name)
                queries = read_json(self.plan(register) / "query_log.json")
                rows = read_json(register / "registry.json")
                self.assertEqual([row["registry_id"] for row in rows], ids)
                self.assertEqual([row["geometry"] for row in rows], [
                    polygon([[x / 1000, y / 1000] for x, y in box(left, 1, 2, 3)])
                    for left in (1, 3)])
                west = tag_on == 101
                summary = read_json(register / "summary.json")
                self.assertEqual(summary["photo_coverage"]["denominator"], 2)
                self.assertEqual(summary["addressless_buildings"], 1 if west else 2)
                self.assertEqual([r["addresses"] for r in rows],
                                 [["Boundary St 9"] if west else [], []])
                self.assertEqual([r["kgiop_ids"] for r in rows],
                                 [["synthetic-shared"] if west else [], []])
                self.assertEqual([q["registry_ids"] for q in queries if q["kind"] == "geosearch"],
                                 [[ids[0]], [ids[1]]])
                self.assertEqual([q["registry_ids"] for q in queries if q["kind"] == "search"],
                                 [[ids[0]]] if west else [])
                self.assertEqual(len(queries), 3 if west else 2)
                audit = read_json(self.root / name / "audit.json")
                self.assertEqual(audit["counts"]["ambiguous_parts"], 0)
                self.assertEqual(audit["ambiguous"], [])
                self.assertEqual(audit["unresolved"], [])
                self.assertEqual(bool(audit.get("ambiguous_metadata")), tag_on == 102)

    def test_shared_way_audit_is_stable_and_keeps_independent_relation_tags(self):
        root = _adjacent(102)
        shared = root.find("way[@id='102']")
        ET.SubElement(shared, "tag", k="addr2:street", v="Alternative St")
        ET.SubElement(shared, "tag", k="addr2:housenumber", v=" 2A ")
        for relation in root.findall("relation"):
            ET.SubElement(relation, "tag", k="addr:full", v="Boundary St 9")
        ET.SubElement(root.find("relation[@id='11']"), "tag", k="ref:kgiop", v="synthetic-shared")
        self.osm.write_bytes(ET.tostring(root))
        register = self.register("direct")
        queries = read_json(self.plan(register) / "query_log.json")
        rows = read_json(register / "registry.json")
        self.assertEqual([r["addresses"] for r in rows], [["Boundary St 9"], ["Boundary St 9"]])
        self.assertEqual([r["kgiop_ids"] for r in rows], [["synthetic-shared"], []])
        text, = [q for q in queries if q["kind"] == "search"]
        self.assertEqual(text["registry_ids"], ["osm/relation/11", "osm/relation/12"])
        audit = read_json(self.root / "direct/audit.json")
        self.assertEqual(audit["ambiguous_metadata"], {"way/102": {
            "owners": ["relation/11", "relation/12"],
            "tags": {tag.get("k"): tag.get("v") for tag in shared.findall("tag")}}})

        root[:] = list(reversed(root))
        for obj in root:
            obj[:] = list(reversed(obj))
        self.osm.write_bytes(ET.tostring(root))
        prepared = self.prepare("permuted")
        for name in ("buildings.geojson", "snapshot.json", "audit.json"):
            self.assertEqual((prepared / name).read_bytes(),
                             (self.root / "direct" / name).read_bytes())
        other = self.root / "no-kgiop"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            geo.main(["--buildings", str(prepared / "buildings.geojson"),
                      "--area", str(prepared / "area.geojson"),
                      "--snapshot", str(prepared / "snapshot.json"), "--no-kgiop",
                      "--out", str(other)])
        self.assertEqual(read_json(other / "registry.json"),
                         [{**r, "kgiop_ids": None} for r in rows])
        self.assertEqual(read_json(self.plan(other) / "query_log.json"), queries)

    def test_shared_outer_of_two_parts_has_one_explicit_building_owner(self):
        root = _adjacent(102)
        _osm_way(root, 104, [1, 2, 5, 6, 3, 4, 1], {"building": "yes"})
        group = _osm_relation(root, 90, "building", [("outline", 104), ("part", 11), ("part", 12)])
        for part in group.findall("member[@role='part']"):
            part.set("type", "relation")
        self.osm.write_bytes(ET.tostring(root))
        register = self.register("parts")
        building, = read_json(register / "registry.json")
        self.assertEqual(building["registry_id"], "osm/way/104")
        self.assertEqual(building["addresses"], ["Boundary St 9"])
        self.assertEqual(building["kgiop_ids"], ["synthetic-shared"])
        rows = read_json(register / "accounting.json")
        self.assertEqual([r["source_id"] for r in rows if "addresses" in r["properties"]],
                         ["way/104"])
        self.assertFalse(read_json(self.root / "parts/audit.json").get("ambiguous_metadata"))

    def test_fragments_multiple_shells_permutations_and_real_change(self):
        root = _district()
        rel = root.find("relation[@id='10']")
        # A second, disconnected shell uses two open chains, both ending at node/52.
        root.remove(root.find("way[@id='13']"))
        _osm_way(root, 51, [50, 51, 52])
        _osm_way(root, 52, [50, 53, 52])
        for ref in ("52", "51"):
            ET.SubElement(rel, "member", type="way", ref=ref, role="outer")
        self.osm.write_bytes(ET.tostring(root))
        first = self.register("original", kgiop=False)
        before = read_json(first / "registry.json")
        self.assertEqual([b["registry_id"] for b in before],
                         ["osm/relation/10", "osm/way/11", "osm/way/12"])
        self.assertTrue(all(b["kgiop_ids"] is None for b in before))
        shape = before[0]["geometry"]
        self.assertEqual(shape["type"], "MultiPolygon")
        self.assertEqual(list(map(len, shape["coordinates"])), [2, 1])
        self.assertEqual(shape["coordinates"][1], _area(11, 1, 1)["coordinates"])
        self.assertEqual(read_json(self.root / "original/audit.json")["fragments"],
                         ["way/20", "way/21", "way/51", "way/52"])

        root[:] = list(reversed(root))
        for obj in root:
            obj[:] = list(reversed(obj))
        self.osm.write_bytes(ET.tostring(root))
        area = _area()
        area["coordinates"][0].reverse()
        write_json(self.area, area)
        second = self.register("reversed", kgiop=False)
        for filename in ("registry.json", "accounting.json", "summary.json"):
            self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())
        one, two = self.root / "original", self.root / "reversed"
        for filename in ("snapshot.json", "area.geojson", "buildings.geojson", "audit.json"):
            self.assertEqual((one / filename).read_bytes(), (two / filename).read_bytes())
        for key in ("osm", "area"):
            self.assertNotEqual(read_json(one / "run.json")["input_sha256"][key],
                                read_json(two / "run.json")["input_sha256"][key])

        root.find("node[@id='52']").set("lon", "0.0120001")
        self.osm.write_bytes(ET.tostring(root))
        changed = self.register("changed", kgiop=False)
        after = read_json(changed / "registry.json")
        self.assertEqual(after[1:], before[1:])
        self.assertNotEqual(after[0]["geometry"], shape)
        self.assertEqual(read_json(first / "summary.json"), read_json(changed / "summary.json"))
        self.assertNotEqual(sha256(one / "buildings.geojson"),
                            sha256(self.root / "changed/buildings.geojson"))

    def test_courtyard_boundary_contact_and_no_clipping(self):
        write_json(self.area, _area(2.5, 2.5, 2))
        courtyard = self.register("courtyard")
        self.assertEqual([r["registry_id"] for r in read_json(courtyard / "registry.json")],
                         ["osm/way/11"])
        write_json(self.area, _area(9, 1, 2))
        boundary = self.register("touch")
        records = read_json(boundary / "registry.json")
        self.assertEqual([r["registry_id"] for r in records], ["osm/way/12", "osm/way/13"])
        self.assertEqual(records[0]["geometry"], _area(8, 1, 1))
        self.assertEqual(records[1]["geometry"], _area(11, 1, 1))
        write_json(self.area, _area(8.5, 1, 1))
        crossed = self.register("crossing")
        self.assertEqual(read_json(crossed / "registry.json"), records[:1])
        self.assertEqual(sha256(self.root / "crossing/buildings.geojson"),
                         sha256(self.root / "courtyard/buildings.geojson"))

    def test_part_parent_equivalence_follows_membership_not_number(self):
        for number, kind in ((10, "relation"), (110, "relation"), (11, "way")):
            with self.subTest(number=number, kind=kind):
                root = _district()
                root.find("relation[@id='10']").set("id", str(number))
                group = _osm_relation(root, 91, "building", [("outline", number), ("part", 14)])
                group.find("member[@role='outline']").set("type", kind)
                self.osm.write_bytes(ET.tostring(root))
                name = f"parents-{number}"
                register = self.register(name)
                audit = read_json(self.root / name / "audit.json")
                owner = f"relation/{number}"
                second = f"{kind}/{number}"
                self.assertEqual(audit["outline_members"], {"way/10": owner})
                self.assertEqual(audit["part_parents"]["way/14"], sorted(["way/10", second]))
                for rel, ref in (("relation/90", "way/10"), ("relation/91", second)):
                    self.assertEqual(audit["relations"][rel]["members"], [
                        {"role": "outline", "ref": ref}, {"role": "part", "ref": "way/14"}])
                linked = kind == "relation"
                unresolved = [] if linked else ["way/14"]
                self.assertEqual(audit["part_roots"]["way/14"],
                                 [owner] if linked else [owner, "way/11"])
                self.assertEqual(audit["ambiguous"], unresolved)
                self.assertEqual(audit["unresolved"], unresolved)
                self.assertEqual(audit["counts"]["ambiguous_parts"], len(unresolved))
                self.assertEqual(audit["counts"]["unresolved_parts"], len(unresolved))
                summary = read_json(register / "summary.json")
                self.assertEqual(summary["eligible_buildings"], 3)
                self.assertEqual(summary["dispositions"]["linked_part"], int(linked))
                self.assertEqual(summary["unresolved_parts"], len(unresolved))
                part, = [a for a in read_json(register / "accounting.json")
                         if a["source_id"] == "way/14"]
                self.assertEqual(part["properties"].get("parent"), owner if linked else None)
                self.assertEqual(part["root_id"], owner if linked else None)
                records = read_json(register / "registry.json")
                owners = [r["registry_id"] for r in records if "way/14" in r["source_ids"]]
                self.assertEqual(owners, ["osm/" + owner] if linked else [])
                self.assertEqual(read_json(self.plan(register) / "summary.json")["queries"], 6)

    def test_unresolved_and_ambiguous_parts_and_shared_addresses(self):
        root = _district()
        _osm_way(root, 70, [30, 31, 32, 33, 30], {"building:part": "yes"})
        _osm_relation(root, 91, "building", [("outline", 11), ("part", 14)])
        ET.SubElement(root.find("way[@id='11']"), "tag", k="addr:full", v="First St 1")
        ET.SubElement(root.find("way[@id='14']"), "tag", k="addr:full", v="Part 14")
        self.osm.write_bytes(ET.tostring(root))
        out = self.register("uncertain")
        audit = read_json(self.root / "uncertain/audit.json")
        self.assertEqual(audit["part_parents"]["way/14"], ["way/10", "way/11"])
        self.assertEqual(audit["part_roots"]["way/14"], ["relation/10", "way/11"])
        self.assertEqual(audit["ambiguous"], ["way/14"])
        self.assertEqual(audit["unresolved"], ["way/14", "way/70"])
        summary = read_json(out / "summary.json")
        self.assertEqual(summary["eligible_buildings"], 3)
        self.assertEqual(summary["unresolved_parts"], 2)
        records = read_json(out / "registry.json")
        self.assertEqual(records[0]["addresses"], ["First St 1", "Second St 2"])
        self.assertEqual(records[1]["addresses"], ["First St 1"])
        for row in read_json(out / "accounting.json"):
            if row["source_id"] in audit["unresolved"]:
                self.assertNotIn("parent", row["properties"])
                self.assertIsNone(row["registry_id"])

    def test_relation_outline_is_the_only_root_and_preserves_address_variants(self):
        root = _district()
        group = root.find("relation[@id='90']")
        group.find("member[@role='outline']").set("type", "relation")
        ET.SubElement(group, "tag", k="addr2:street", v="Third St")
        ET.SubElement(group, "tag", k="addr2:housenumber", v="4")
        self.osm.write_bytes(ET.tostring(root))
        out = self.register("group")
        records = read_json(out / "registry.json")
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["addresses"], ["First St 1", "Second St 2", "Third St 4"])
        rows = {r["source_id"]: r for r in read_json(out / "accounting.json")}
        self.assertNotIn("relation/90", rows)
        self.assertEqual(rows["way/14"]["properties"]["parent"], "relation/10")
        self.assertEqual(rows["way/10"]["properties"]["addresses"], ["Second St 2"])

    def rejected(self, name, message, **options):
        with self.assertRaisesRegex(ValueError, message):
            self.prepare(name, **options)
        self.assert_failed_preparation(self.root / name, message)

    def assert_failed_preparation(self, out, message):
        record = read_json(out / "run.json")
        self.assertEqual(record["status"], "failed")
        events = [json.loads(line) for line in (out / "events.jsonl").read_bytes().splitlines()]
        self.assertEqual(events[-1]["event_type"], "failed")
        self.assertEqual(events[-1]["error"], record["error"])
        self.assertNotIn("artifact_saved", [event["event_type"] for event in events])
        self.assertRegex(record["error"], message)
        for filename in ("buildings.geojson", "snapshot.json", "area.geojson",
                         "audit.json", "registry.json"):
            self.assertFalse((out / filename).exists())
        return record

    def test_identical_root_membership_stops_before_publication(self):
        message = r"relation/10 and relation/110.*identical outer and inner.*[Rr]eview"
        reasons = set()
        for name in ("two_ids", "members_reversed", "reversed", "different_address"):
            with self.subTest(name=name):
                root = _district_with_untagged_outer(110)
                other = root.find("relation[@id='110']")
                if name == "members_reversed":
                    other[:] = [*other.findall("tag"), *reversed(other.findall("member"))]
                elif name == "reversed":
                    other[:] = list(reversed(other))
                    root[:] = list(reversed(root))
                elif name == "different_address":
                    other.find("tag[@k='addr:full']").set("v", "Other St 4")
                raw, area = ET.tostring(root), self.area.read_bytes()
                self.osm.write_bytes(raw)
                out, stderr = self.root / name, io.StringIO()
                with redirect_stderr(stderr), redirect_stdout(io.StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    prepare.main(["--osm", str(self.osm), "--area", str(self.area),
                                  "--snapshot-date", "2026-12-17", "--source-ref", "SYNTHETIC",
                                  "--out", str(out)])
                self.assertEqual(error.exception.code, 1)
                self.assertEqual((self.osm.read_bytes(), self.area.read_bytes()), (raw, area))
                record = self.assert_failed_preparation(out, message)
                self.assertIn(record["error"], stderr.getvalue())
                reasons.add(record["error"])
                self.assertEqual(record["input_sha256"],
                                 {"osm": sha256(self.osm), "area": sha256(self.area)})
        self.assertEqual(len(reasons), 1)

    def test_conflicting_id_missing_references_and_broken_rings_fail_closed(self):
        for name, message in (("conflict", "way/10.*conflicting"),
                              ("absent-node", "way/10.*node/11"),
                              ("absent-way", "relation/10.*way/20"),
                              ("same-position", "relation/10.*ring.*node/"),
                              ("branch", "relation/10.*ambiguous ring"),
                              ("open", "way/12.*Open"),
                              ("off-grid", "node/10.*grid"),
                              ("self-crossing", "way/12.*intersecting"),
                              ("unsupported", "relation/10.*unsupported"),
                              ("point", "node/10.*unsupported")):
            with self.subTest(name=name):
                root = _district()
                if name == "conflict":
                    _osm_way(root, 10, [20, 21, 22, 20])
                elif name == "absent-node":
                    root.remove(root.find("node[@id='11']"))
                elif name == "absent-way":
                    root.remove(root.find("way[@id='20']"))
                elif name == "same-position":
                    ET.SubElement(root, "node", id="99", lon="0.002", lat="0.002")
                    root.find("way[@id='20']/nd").set("ref", "99")
                elif name == "branch":
                    _osm_way(root, 80, [20, 22])
                    ET.SubElement(root.find("relation[@id='10']"), "member",
                                  role="inner", type="way", ref="80")
                elif name == "open":
                    way = root.find("way[@id='12']")
                    way.remove(way.find("nd"))
                elif name == "off-grid":
                    root.find("node[@id='10']").set("lat", "0.00100001")
                elif name == "self-crossing":
                    way = root.find("way[@id='12']")
                    way[1], way[2] = way[2], way[1]
                elif name == "unsupported":
                    root.find("relation[@id='10']/tag[@k='type']").set("v", "site")
                else:
                    ET.SubElement(root.find("node[@id='10']"), "tag", k="building", v="yes")
                self.osm.write_bytes(ET.tostring(root))
                self.rejected(name, message)

    def test_id_repeats_and_nonbuilding_objects_are_audited(self):
        root = _district()
        root.append(copy.deepcopy(root.find("way[@id='11']")))
        ET.SubElement(root, "node", id="71", lon="0.05", lat="0.1")
        _osm_way(root, 71, [71, 10], {"highway": "footway"})
        self.osm.write_bytes(ET.tostring(root))
        out = self.prepare("unused")
        audit = read_json(out / "audit.json")
        self.assertEqual(audit["unused"], ["node/71", "way/71"])
        self.assertEqual(audit["repeats"], {"way/11": 1})
        self.assertEqual(audit["counts"]["features"], 6)

    def test_hole_needs_exactly_one_shell(self):
        for extra in (True, False):
            root = _district()
            rel = root.find("relation[@id='10']")
            ET.SubElement(rel, "member", role="outer", type="way", ref="11")
            if extra:
                # A second enclosing shell would make ownership ambiguous.
                for n in range(4):
                    nd = root.find(f"node[@id='{30 + n}']")
                    lon, lat = box(0, 0, 8, 8)[n]
                    nd.set("lon", str(lon / 1000))
                    nd.set("lat", str(lat / 1000))
            else:
                rel.remove(rel.find("member[@ref='10']"))
            self.osm.write_bytes(ET.tostring(root))
            self.rejected(f"hole-{extra}", "relation/10.*Hole.*unique shell")

    def test_dtd_and_invalid_study_area_rejected(self):
        raw = self.osm.read_bytes()
        self.osm.write_bytes(b'<!DOCTYPE osm SYSTEM "https://example.invalid/osm.dtd">' + raw)
        self.rejected("external", "DTD")
        self.osm.write_bytes(raw)
        for index, invalid in enumerate(({"type": "Feature", "geometry": _area()},
                                         polygon(box(0, 0, 1, 1), box(2, 2, 1, 1)),
                                         polygon(box(0, 0, 1, 1)[:-1]))):
            write_json(self.area, invalid)
            self.rejected(f"area-{index}", "geometry|Hole|ring")

    def test_staged_geometry_tamper_prevents_publication(self):
        def altered(path, value):
            write_json(path, value)
            if path.name == "snapshot.json":
                (path.parent / "buildings.geojson").write_bytes(b"{}")

        with patch.object(prepare, "write_json", altered):
            self.rejected("changed-stage", "changed.*buildings.geojson")

    def test_stale_inputs_and_occupied_output(self):
        out = self.prepare("saved", osm_sha256=sha256(self.osm), area_sha256=sha256(self.area))
        before = {p: sha256(p) for p in out.iterdir()}
        with self.assertRaises(FileExistsError):
            self.prepare("saved")
        self.assertEqual(before, {p: sha256(p) for p in out.iterdir()})
        self.rejected("stale-osm", "mismatch for osm", osm_sha256="0" * 64)
        self.rejected("stale-area", "mismatch for area", area_sha256="0" * 64)
        prepared = out / "buildings.geojson"
        changed = self.root / "changed.geojson"
        changed.write_bytes(prepared.read_bytes() + b" ")
        sources = {"area": out / "area.geojson", "snapshot": out / "snapshot.json",
                   "buildings": changed}
        with self.assertRaisesRegex(ValueError, "buildings_sha256"):
            geo.run(self.root / "bad-import", sources)
        self.assertEqual(read_json(self.root / "bad-import/run.json")["status"], "failed")
        self.assertFalse((self.root / "bad-import/registry.json").exists())


if __name__ == "__main__":
    unittest.main()
