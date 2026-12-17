"""GEO-001. Import an assembled, local OSM building snapshot without searching for photos."""
from __future__ import annotations

import argparse
import importlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

from .agentic.runner import complete_run
from .agentic.store import _id
from .history_features import Fingerprints, SPLITS
from .io import sha256, strict_json_decoder, write_json

geo = importlib.import_module(".2026-12-17_geo_polygon", __package__)
RunStore = importlib.import_module(".2026-10-14_temporal_experiment", __package__).RunStore

SEARCH = ("not_searched", "searched_no_matches", "source_unavailable", "searched_with_matches")
DISPOSITIONS = ("included", "outside", "duplicate", "linked_part", "unresolved")
PROPERTIES = {"osm_type", "osm_id", "role"}
OPTIONAL = {"parent", "addresses", "project_link", "kgiop_ids", "search_status"}


def _fields(value, required, name, optional=()):
    if not isinstance(value, dict) or not required <= value.keys():
        raise ValueError(f"{name} requires {sorted(required)}")
    extra = value.keys() - required - set(optional)
    if extra:
        raise ValueError(f"Unexpected {name} fields: {sorted(extra)}")


def _validate_snapshot(snapshot, hashes):
    expected = {name + "_sha256": digest for name, digest in hashes.items()
                if name != "snapshot"}
    _fields(snapshot, {"source", "snapshot_date", "coordinate_order", *expected}, "snapshot")
    if snapshot["source"] != "OpenStreetMap" or snapshot["coordinate_order"] != "lon,lat":
        raise ValueError("Expected OpenStreetMap and explicit WGS84 lon,lat order")
    day = snapshot["snapshot_date"]
    try:
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("snapshot_date must be a calendar date YYYY-MM-DD") from None
    for key, digest in expected.items():
        if snapshot[key] != digest:
            raise ValueError(f"Snapshot hash mismatch: {key}")


def _assignments(split):
    if (not isinstance(split, dict) or split.get("mode") != "reviewed"
            or split.get("development_only") is not False):
        raise ValueError("Expected a reviewed preparation split.json")
    owners = split.get("building_assignments")
    if (not isinstance(owners, dict) or not owners
            or any(not isinstance(v, str) or v not in SPLITS for v in owners.values())):
        raise ValueError("Expected frozen reviewed building_assignments")
    return owners


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_link(link, assignments):
    fields = {"building_id", "metadata_status"}
    if isinstance(link, dict) and link.get("metadata_status") == "reviewed":
        _fields(link, fields | {"reviewer", "match_basis", "evidence"}, "reviewed link")
        if (link["match_basis"] not in ("footprint_review", "documented_identity")
                or not _text(link["reviewer"]) or not _text(link["evidence"])):
            raise ValueError("Reviewed identity requires a reviewer, match basis and evidence")
        building = _id(link["building_id"], "building_id")
        if building not in assignments:
            raise ValueError(f"Missing reviewed split assignment for {building}")
    else:
        _fields(link, fields, "pending link")
        _id(link["building_id"], "building_id")
        if link["metadata_status"] != "pending":
            raise ValueError("Expected reviewed or pending project link")


def _validate_properties(props, assignments):
    _fields(props, PROPERTIES, "properties", OPTIONAL)
    kind, number, role = props["osm_type"], props["osm_id"], props["role"]
    if kind not in ("way", "relation") or type(number) is not int or number <= 0:
        raise ValueError("Expected way/relation and positive integer osm_id")
    if role not in ("building", "member", "part"):
        raise ValueError("Expected building, member or part role")
    if "parent" in props:
        parent = props["parent"]
        if (role == "building" or not isinstance(parent, str)
                or not re.fullmatch(r"(way|relation)/[1-9][0-9]*", parent)):
            raise ValueError("Only members and parts take an explicit type/id parent")
    if role == "member" and (kind != "way" or not props.get("parent", "").startswith("relation/")):
        raise ValueError("An outline member must be a way with a relation parent")
    if "search_status" in props and (role != "building" or props["search_status"] not in SEARCH):
        raise ValueError("Expected a building-level search_status")
    for field in ("addresses", "kgiop_ids"):
        values = props.get(field, [])
        if not isinstance(values, list) or not all(map(_text, values)):
            raise ValueError(f"{field} must be a list of nonblank strings")
    if "project_link" in props:
        _validate_link(props["project_link"], assignments)
    return f"{kind}/{number}"


def _read_objects(document, area, assignments):
    _fields(document, {"type", "features"}, "export")
    if document["type"] != "FeatureCollection" or not isinstance(document["features"], list):
        raise ValueError("Expected a GeoJSON FeatureCollection")
    objects, repeats, included = {}, Counter(), set()
    for index, feature in enumerate(document["features"]):
        key = f"feature {index}"
        try:
            _fields(feature, {"type", "geometry", "properties"}, "feature")
            if feature["type"] != "Feature":
                raise ValueError("Expected Feature")
            props = feature["properties"]
            key = _validate_properties(props, assignments)
            parts = geo.polygons(feature["geometry"])
            if key in objects:
                if feature != objects[key]:
                    raise ValueError("Conflicting duplicate OSM ID")
                repeats[key] += 1
                continue
            objects[key] = feature
            if props["role"] == "building" and any(geo.intersects(p, area) for p in parts):
                included.add(key)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    return objects, repeats, included


def _root(key, properties):
    """Only explicit ownership. A part may point to an exported outline member."""
    props = properties[key]
    if props["role"] == "building":
        return key
    parent = props.get("parent")
    target = properties.get(parent, {})
    if props["role"] == "part" and target.get("role") == "member":
        parent = target["parent"]
        target = properties.get(parent, {})
    return parent if target.get("role") == "building" else None


def _link(members, claims, assignments):
    links = [p["project_link"] for p in members if "project_link" in p]
    ids = {link["building_id"] for link in links}
    if not ids:
        return "unlinked", None, None
    if len(ids) > 1 or any(len(claims[i]) > 1 for i in ids):
        return "ambiguous", None, None
    if not any(link["metadata_status"] == "reviewed" for link in links):
        return "pending", None, None
    building = links[0]["building_id"]
    return "reviewed", building, assignments[building]


def _counts(rows, field, labels):
    counts = Counter(row[field] for row in rows)
    return {label: counts[label] for label in labels}


def _summary(registry, accounting):
    counts = _counts(accounting, "disposition", DISPOSITIONS)
    search = _counts(registry, "search_status", SEARCH)
    total = len(registry)
    matched = search["searched_with_matches"]
    unknown = search["not_searched"] + search["source_unavailable"]
    return {
        "raw_objects": len(accounting), "dispositions": counts,
        "eligible_buildings": total,
        "unresolved_parts": sum(a["disposition"] == "unresolved"
                                and a["properties"]["role"] == "part" for a in accounting),
        "addressless_buildings": sum(not b["addresses"] for b in registry),
        "links": _counts(registry, "link_status",
                         ("reviewed", "pending", "ambiguous", "unlinked")),
        "search_status": search,
        "photo_coverage": {"denominator": total, "matched_buildings": matched,
                           "unknown_buildings": unknown,
                           "fraction": matched / total if total and not unknown else None},
    }


def inventory(document, study_area, assignments, *, kgiop=True):
    """Reconcile typed objects first. Only a root footprint can give a group membership."""
    area, = geo.polygons(study_area, study_area=True)
    objects, repeats, included = _read_objects(document, area, assignments)
    properties = {key: f["properties"] for key, f in objects.items()}
    groups, claims = defaultdict(list), defaultdict(set)
    accounting = []
    for key in sorted(objects):
        props = properties[key]
        root = _root(key, properties)
        if root is not None:
            groups[root].append(key)
        if "project_link" in props:
            # Include outside and unresolved claims in the ambiguity check.
            claims[props["project_link"]["building_id"]].add(root or key)
        if root is None:
            disposition = "unresolved"
            reason = "missing_parent" if "parent" not in props else "unresolved_parent"
        elif root != key:
            disposition = "linked_part" if props["role"] == "part" else "duplicate"
            reason = "explicit_parent"
        else:
            disposition = "included" if root in included else "outside"
            reason = geo.RULE
        row = {"source_id": key, "root_id": root,
               "registry_id": f"osm/{root}" if root in included else None,
               "disposition": disposition, "reason": reason,
               "properties": {k: v for k, v in props.items() if kgiop or k != "kgiop_ids"},
               "geometry": objects[key]["geometry"]}
        accounting.append(row)
        for _ in range(repeats[key]):
            accounting.append({**row, "disposition": "duplicate", "reason": "identical_repeat"})

    registry = []
    for root in sorted(included):
        members = [properties[s] for s in groups[root]]
        status, building, split = _link(members, claims, assignments)
        heritage = {i for p in members for i in p.get("kgiop_ids", [])} if kgiop else None
        registry.append({
            "registry_id": f"osm/{root}", "source_ids": groups[root],
            "geometry": objects[root]["geometry"],
            "addresses": sorted({a for p in members for a in p.get("addresses", [])}),
            "kgiop_ids": sorted(heritage) if kgiop else None,
            "link_status": status, "building_id": building, "split": split,
            "search_status": properties[root].get("search_status", "not_searched"),
        })
    return registry, accounting, _summary(registry, accounting)


def _example(paths):
    """Procedural local fixture. All coordinates, addresses and identifiers are synthetic."""
    def box(x, y, size):
        corners = [(x, y), (x + size, y), (x + size, y + size), (x, y + size), (x, y)]
        return [[lon / 1000, lat / 1000] for lon, lat in corners]

    def feature(number, outer, *holes, kind="way", role="building", **extra):
        return {"type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [outer, *holes]},
                "properties": {"osm_type": kind, "osm_id": number, "role": role, **extra}}

    corner = box(1, 1, 6)
    features = [
        feature(10, corner, box(2, 2, 4)[::-1], kind="relation",
                addresses=["First St 1"], kgiop_ids=["synthetic-1"]),
        feature(10, corner, role="member", parent="relation/10", addresses=["Second St 2"]),
        feature(11, box(3, 3, 1)),
        feature(12, box(8, 1, 1), addresses=["First St 3"]),
        feature(13, box(11, 1, 1)),
        feature(14, box(1, 1, 1), role="part", parent="way/10"),
    ]
    write_json(paths["buildings"], {"type": "FeatureCollection", "features": features})
    write_json(paths["area"], {"type": "Polygon", "coordinates": [box(0, 0, 10)]})
    write_json(paths["snapshot"], {
        "source": "OpenStreetMap", "snapshot_date": "2026-12-17",
        "coordinate_order": "lon,lat", "buildings_sha256": sha256(paths["buildings"]),
        "area_sha256": sha256(paths["area"]),
    })


def _inputs(folder, sources, example, fingerprints):
    folder.mkdir()
    paths = {"area": folder / "area.geojson", "buildings": folder / "buildings.geojson",
             "snapshot": folder / "snapshot.json"}
    if "split" in sources:
        paths["split"] = folder / "split.json"
    if example:
        _example(paths)
    hashes = {}
    for name, path in paths.items():
        expected = None
        if not example:
            source = Path(sources[name])
            if not source.is_file():
                raise ValueError(f"Expected a local {name} file: {source}")
            expected = fingerprints.add(source)
            shutil.copyfile(source, path)
        hashes[name] = fingerprints.add(path, expected)
    return paths, hashes


def run(out, sources, *, example=False, kgiop=True):
    config = {"profile": "geo-001-v1", "inclusion_rule": geo.RULE,
              "boundary_contact": "include", "coordinate_order": "lon,lat",
              "synthetic": example, "kgiop": kgiop, "search_performed": False,
              "inputs": {key: str(path.expanduser().resolve()) for key, path in sources.items()}}
    journal = RunStore(out, config)
    journal.record["kind"] = "osm_building_registry"
    try:
        write_json(journal.out / "run.json", journal.record)
        fingerprints = Fingerprints()
        paths, hashes = _inputs(journal.out / "inputs", config["inputs"], example, fingerprints)
        journal.record["input_sha256"] = hashes

        def read(name):
            return strict_json_decoder().decode(paths[name].read_text(encoding="utf-8"))

        snapshot = read("snapshot")
        _validate_snapshot(snapshot, hashes)
        owners = _assignments(read("split")) if "split" in paths else {}
        journal.record["snapshot"] = snapshot
        journal.contract({"config": config, "snapshot": snapshot, "input_sha256": hashes})
        registry, accounting, summary = inventory(read("buildings"), read("area"), owners,
                                                  kgiop=kgiop)
        fingerprints.verify()
        outputs = {"registry": registry, "accounting": accounting, "summary": summary}
        for name, value in outputs.items():
            destination = journal.out / (name + ".json")
            write_json(destination, value)
            journal.event("artifact_saved", path=destination.name, sha256=sha256(destination))
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh, local output directory")
    parser.add_argument("--example", action="store_true", help="Import a synthetic example")
    parser.add_argument("--buildings", type=Path, help="Assembled OSM GeoJSON FeatureCollection")
    parser.add_argument("--area", type=Path, help="Study area GeoJSON Polygon geometry")
    parser.add_argument("--snapshot", type=Path, help="Source, date, coordinate order and SHA-256")
    parser.add_argument("--split", type=Path, help="Frozen reviewed split.json for project links")
    parser.add_argument("--no-kgiop", action="store_true", help="Omit supplied heritage IDs")
    args = parser.parse_args(argv)
    sources = {key: getattr(args, key) for key in ("buildings", "area", "snapshot", "split")
               if getattr(args, key) is not None}
    if args.example and sources:
        parser.error("--example does not accept local files")
    if not args.example and not {"buildings", "area", "snapshot"} <= sources.keys():
        parser.error("Supply --buildings, --area and --snapshot, or use --example")
    if args.out.expanduser().exists():
        parser.error("Choose a fresh --out directory for each import")
    try:
        with redirect_stdout(sys.stderr):  # Keep Fingerprints progress out of the JSON output.
            summary = run(args.out, sources, example=args.example, kgiop=not args.no_kgiop)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"GEO-001: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
