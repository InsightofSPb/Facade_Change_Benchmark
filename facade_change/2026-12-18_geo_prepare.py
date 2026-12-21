"""GEO-001a. Assemble a local, reference-complete OSM XML extract for GEO-001."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .agentic.runner import complete_run
from .history_features import Fingerprints
from .io import strict_json_decoder, write_json

registry = importlib.import_module(".2026-12-17_geo_import", __package__)
geo = registry.geo


class _LocalTree(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError("OSM XML must not contain a DTD or entity declarations")


@dataclass(frozen=True)
class _Object:
    tags: dict
    point: tuple = ()
    nodes: tuple = ()
    members: tuple = ()


def _key(kind, number):
    if kind not in ("node", "way", "relation") or not re.fullmatch("[1-9][0-9]*", number):
        raise ValueError(f"Invalid OSM type or positive ID: {kind}/{number}")
    return f"{kind}/{number}"


def _metadata_tag(name):
    return name.startswith(("addr:", "addr2:")) or name == "ref:kgiop"


def _object(elem, key):
    tags, nodes, members = {}, [], []
    if elem.get("visible", "true") != "true" or elem.get("action") == "delete":
        raise ValueError(f"{key}: expected a visible snapshot object")
    for child in elem:
        if len(child):
            raise ValueError(f"{key}: unexpected nested XML under {child.tag}")
        if child.tag == "tag":
            name, value = child.get("k"), child.get("v")
            if not name or value is None or name in tags:
                raise ValueError(f"{key}: missing or repeated tag {name}")
            # Keep original values for the audit. Trim only when projecting metadata.
            tags[name] = value if _metadata_tag(name) else value.strip()
        elif elem.tag == "way" and child.tag == "nd":
            nodes.append(_key("node", child.get("ref", "")))
        elif elem.tag == "relation" and child.tag == "member":
            ref = _key(child.get("type"), child.get("ref", ""))
            members.append((child.get("role", ""), ref))
        else:
            raise ValueError(f"{key}: unsupported child {child.tag}")
    if elem.tag == "node":
        values = [elem.get(k, "") for k in ("lon", "lat")]
        if not all(re.fullmatch(r"-?[0-9]+(?:\.[0-9]{1,7}0*)?", v) for v in values):
            raise ValueError(f"{key}: expected decimal WGS84 coordinates on the 1e-7 grid")
        try:
            return _Object(tags, point=geo._point(list(map(float, values))))
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    if elem.tag == "way":
        if len(nodes) < 2:
            raise ValueError(f"{key}: missing way geometry")
        # Only orientation may change. Never sort vertices within a chain.
        return _Object(tags, nodes=tuple(min(nodes, nodes[::-1])))
    return _Object(tags, members=tuple(sorted(members)))


def _parse(raw):
    try:
        root = ET.fromstring(raw, parser=ET.XMLParser(target=_LocalTree()))
    except (ET.ParseError, LookupError) as exc:
        raise ValueError(f"Invalid OSM XML: {exc}") from exc
    if root.tag != "osm" or root.get("version", "0.6") != "0.6":
        raise ValueError("Expected an OSM XML 0.6 snapshot")
    objects, repeats = {}, Counter()
    for elem in root:
        if elem.tag == "bounds" and not len(elem):
            continue
        key = _key(elem.tag, elem.get("id", ""))
        item = _object(elem, key)
        if key in objects:
            if objects[key] != item:
                raise ValueError(f"{key}: conflicting duplicate OSM ID")
            repeats[key] += 1
        objects[key] = item
    objects = dict(sorted(objects.items()))
    for key, item in objects.items():
        refs = item.nodes or (ref for _, ref in item.members)
        for ref in refs:
            if ref not in objects:
                raise ValueError(f"{key}: missing {ref} in local export")
    return objects, dict(sorted(repeats.items()))


def _orient(ring, inner=False):
    """Choose winding and start on GEO-001's validated integer grid."""
    points = ring[:-1]
    area2 = sum(x * v - y * u for (x, y), (u, v) in zip(ring, ring[1:]))
    if (area2 < 0) != inner:
        points = points[::-1]
    start = points.index(min(points))
    return points[start:] + points[:start] + [points[start]]


def _geometry(parts):
    coordinates = []
    for shell, *holes in sorted(parts):
        rings = [shell, *sorted(holes)]
        coordinates.append([[[x / geo.SCALE, y / geo.SCALE] for x, y in r] for r in rings])
    if len(coordinates) == 1:
        return {"type": "Polygon", "coordinates": coordinates[0]}
    return {"type": "MultiPolygon", "coordinates": coordinates}


def _rings(objects, ways, inner=False):
    """An open endpoint must have exactly one continuation in its role."""
    endpoints = defaultdict(list)
    for key in ways:
        nodes = objects[key].nodes
        if nodes[0] != nodes[-1]:
            endpoints[nodes[0]].append(key)
            endpoints[nodes[-1]].append(key)
    for node, incident in endpoints.items():
        if len(incident) != 2:
            raise ValueError(f"Broken or ambiguous ring at {node} in {incident}")

    rings, used = [], set()
    for first in sorted(ways):
        if first in used:
            continue
        used.add(first)
        chain = list(objects[first].nodes)
        while chain[-1] != chain[0]:
            following, = [w for w in endpoints[chain[-1]] if w not in used]
            used.add(following)
            segment = objects[following].nodes
            if segment[0] != chain[-1]:
                segment = segment[::-1]
            chain.extend(segment[1:])
        positions = [[n / geo.SCALE for n in objects[node].point] for node in chain]
        try:
            rings.append(_orient(geo._ring(positions), inner))
        except ValueError as exc:
            raise ValueError(f"Ring starting at {first}: {exc}") from exc
    return sorted(rings)


def _multipolygon(objects, members):
    outer = [ref for role, ref in members if role == "outer"]
    inner = [ref for role, ref in members if role == "inner"]
    if not outer or len(outer) + len(inner) != len(members):
        raise ValueError(f"Expected explicit outer and inner roles: {members}")
    if any(not objects[ref].nodes for _, ref in members):
        raise ValueError(f"Only way members supported in a multipolygon: {members}")
    shells = [[r] for r in _rings(objects, outer)]
    for hole in _rings(objects, inner, inner=True):
        owners = [p for p in shells if not geo._boundaries_meet(p[0], hole)
                  and geo._inside(hole[0], p[0])]
        if len(owners) != 1:
            raise ValueError(f"Hole in {inner} needs a unique shell in {outer}")
        owners[0].append(hole)
    return _geometry(shells)


def _tagged(tags, key):
    return tags.get(key, "").lower() not in ("", "no", "false", "0")


def _addresses(tags):
    values = set()
    for prefix in ("addr:", "addr2:"):
        full = tags.get(prefix + "full", "").strip()
        if full:
            values.add(full)
        street = tags.get(prefix + "street", "").strip() or tags.get(prefix + "place", "").strip()
        number = tags.get(prefix + "housenumber", "").strip()
        if street and number:
            values.add(f"{street} {number}")
    return values


def _roles(objects):
    """type=building links footprints. Its outline owns the geometry."""
    roles, outlines, parents = {}, defaultdict(list), defaultdict(set)
    for key, item in objects.items():
        if key.startswith("relation/") and item.tags.get("type") == "building":
            outline = [ref for role, ref in item.members if role == "outline"]
            invalid = any(role not in ("outline", "part") or ref == key
                          for role, ref in item.members)
            if len(outline) != 1 or invalid or _tagged(item.tags, "building:part"):
                raise ValueError(f"{key}: unsupported building relation {item.members}")
            outlines[outline[0]].append(key)
            for role, ref in item.members:
                if role == "part":
                    parents[ref].add(outline[0])
        elif _tagged(item.tags, "building:part"):
            roles[key] = "part"
        elif _tagged(item.tags, "building"):
            roles[key] = "building"

    for key in parents:
        roles[key] = "part"
    for key in outlines:
        if roles.get(key) == "part":
            raise ValueError(f"{key}: conflicting part and outline roles in {outlines[key]}")
        roles[key] = "building"
    for key, role in sorted(roles.items()):
        item = objects[key]
        if item.point or (not item.nodes and item.tags.get("type") != "multipolygon"):
            raise ValueError(f"{key}: unsupported building topology, need way or multipolygon")
        if item.tags.get("area") == "no":
            raise ValueError(f"{key}: non-area building geometry")
        if role == "part":
            parents.setdefault(key, set())
    return roles, outlines, parents


def _outer_metadata(objects, outer_ways, part_roots):
    """Resolve ownership across all multipolygons before passing on any tags."""
    contributors, ambiguous = defaultdict(list), {}
    for ref, polygons in sorted(outer_ways.items()):
        owners = {root for key in polygons for root in (part_roots.get(key) or [key])}
        if len(owners) == 1:
            # Keep a single part's metadata on the part. A shared way with one
            # proven root supplies that building once, without choosing a part.
            target, = polygons if len(polygons) == 1 else owners
            contributors[target].append(ref)
        else:
            tags = {k: v for k, v in sorted(objects[ref].tags.items()) if _metadata_tag(k)}
            if tags:
                ambiguous[ref] = {"owners": sorted(owners), "tags": tags}
    return contributors, ambiguous


def _assemble(objects):
    roles, outlines, parents = _roles(objects)
    shapes, members, fragments = {}, {}, set()
    root_by_members = {}
    outer_ways = defaultdict(set)
    used = set(roles)
    used.update(group for groups in outlines.values() for group in groups)
    for key, item in objects.items():
        if not key.startswith("relation/") or item.tags.get("type") != "multipolygon":
            continue
        if key not in roles:
            tagged = [ref for role, ref in item.members if role != "inner" and ref in roles]
            if tagged:
                raise ValueError(f"{key}: unclassified multipolygon with building ways {tagged}")
            continue
        if len({ref for _, ref in item.members}) != len(item.members):
            raise ValueError(f"{key}: repeated multipolygon member {item.members}")
        try:
            shapes[key] = _multipolygon(objects, item.members)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        if roles[key] == "building":
            # _object sorts (role, typed way ID) pairs, including every inner ring.
            first = root_by_members.setdefault(item.members, key)
            if first != key:
                raise ValueError(
                    f"{first} and {key} are building roots with identical outer and inner "
                    "way references. Review both relations in the source export."
                )
        for role, ref in item.members:
            used.add(ref)
            nodes = objects[ref].nodes
            closed = nodes[0] == nodes[-1]
            if not closed:
                if ref in outlines or ref in parents or (role == "inner" and ref in roles):
                    raise ValueError(f"{key}: {ref} cannot be both a fragment and a footprint")
                fragments.add(ref)
            if role != "outer":
                continue
            if ref in roles and roles[ref] != roles[key]:
                raise ValueError(f"{key}: conflicting role for outer {ref}")
            if closed and ref in roles:
                if roles[key] != "building":
                    raise ValueError(f"{key}: unsupported duplicate outline of part {ref}")
                if ref in members:
                    raise ValueError(f"{ref}: ambiguous membership in {members[ref]}, {key}")
                members[ref] = key
            else:
                outer_ways[ref].add(key)

    # GEO-001 follows a part's explicit member link one step to its building.
    part_roots = {part: sorted({members.get(ref, ref) for ref in refs})
                  for part, refs in sorted(parents.items())}
    contributors, ambiguous_metadata = _outer_metadata(objects, outer_ways, part_roots)
    features = []
    for key in sorted(roles.keys() - fragments):
        item = objects[key]
        role = "member" if key in members else roles[key]
        kind, number = key.split("/")
        props = {"osm_type": kind, "osm_id": int(number), "role": role}
        if role == "member":
            props["parent"] = members[key]
        elif role == "part" and len(part_roots[key]) == 1:
            refs = parents[key]
            props["parent"] = next(iter(refs)) if len(refs) == 1 else part_roots[key][0]
        sources = [objects[k].tags for k in (key, *outlines.get(key, ()), *contributors[key])]
        addresses = sorted({a for tags in sources for a in _addresses(tags)})
        heritage = sorted({v for t in sources if (v := t.get("ref:kgiop", "").strip())})
        if addresses:
            props["addresses"] = addresses
        if heritage:
            props["kgiop_ids"] = heritage
        try:
            if item.nodes:
                if item.nodes[0] != item.nodes[-1]:
                    raise ValueError("Open standalone footprint")
                shapes[key] = _geometry([_rings(objects, [key])])
            geo.polygons(shapes[key])
            registry._validate_properties(props, {})
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        features.append({"type": "Feature", "geometry": shapes[key], "properties": props})

    used_nodes = {node for key in used for node in objects[key].nodes}
    audit = {
        "unused": sorted(objects.keys() - used - used_nodes),
        "way_nodes": {k: o.nodes for k, o in objects.items() if o.nodes},
        "relations": {k: {"type": o.tags.get("type"),
                          "members": [{"role": role, "ref": ref} for role, ref in o.members]}
                      for k, o in objects.items() if k.startswith("relation/")},
        "addresses": {k: sorted(values) for k, o in objects.items()
                      if (values := _addresses(o.tags))},
        "fragments": sorted(fragments),
        "outline_members": dict(sorted(members.items())),
        "part_parents": {k: sorted(v) for k, v in sorted(parents.items())},
        "ambiguous": [k for k, v in part_roots.items() if len(v) > 1],
        "unresolved": [k for k, v in part_roots.items() if len(v) != 1],
    }
    multiple = {k: roots for k, roots in part_roots.items() if len(parents[k]) > 1}
    if multiple:
        audit["part_roots"] = multiple
    if ambiguous_metadata:
        audit["ambiguous_metadata"] = ambiguous_metadata
    return {"type": "FeatureCollection", "features": features}, audit


def _publish(journal, fingerprints, buildings, area, audit, day):
    """Publish the snapshot only after validating all staged bytes and inputs."""
    with TemporaryDirectory(dir=journal.out) as temp:
        stage = Path(temp)
        write_json(stage / "buildings.geojson", buildings)
        write_json(stage / "area.geojson", area)
        hashes = {k: fingerprints.add(stage / (k + ".geojson")) for k in ("buildings", "area")}
        snapshot = {"source": "OpenStreetMap", "snapshot_date": day, "coordinate_order": "lon,lat",
                    "buildings_sha256": hashes["buildings"], "area_sha256": hashes["area"]}
        registry._validate_snapshot(snapshot, hashes)
        write_json(stage / "snapshot.json", snapshot)
        write_json(stage / "audit.json", audit)
        checksums = {"audit.json": fingerprints.add(stage / "audit.json"),
                     "buildings.geojson": hashes["buildings"], "area.geojson": hashes["area"],
                     "snapshot.json": fingerprints.add(stage / "snapshot.json")}
        fingerprints.verify()
        for name, checksum in checksums.items():
            (stage / name).replace(journal.out / name)
            journal.event("artifact_saved", path=name, sha256=checksum)
        journal.record["snapshot"] = snapshot


def run(out, osm, area, snapshot_date, source_ref, *, osm_sha256=None, area_sha256=None):
    sources = {"osm": Path(osm).expanduser().resolve(), "area": Path(area).expanduser().resolve()}
    expected = {"osm": osm_sha256, "area": area_sha256}
    config = {"profile": "geo-001a-osm-xml-v1", "source_ref": source_ref,
              "snapshot_date": snapshot_date, "coordinate_order": "lon,lat",
              "inputs": {k: str(path) for k, path in sources.items()}, "expected_sha256": expected}
    journal = registry.RunStore(out, config)
    journal.record["kind"] = "osm_export_preparation"
    try:
        write_json(journal.out / "run.json", journal.record)
        if not registry._text(source_ref):
            raise ValueError("Expected a reviewed source reference")
        if sources["osm"].suffix != ".osm":
            raise ValueError("Expected uncompressed local .osm XML")
        for name, path in sources.items():
            if not path.is_file():
                raise ValueError(f"Expected a local {name} file: {path}")
        fingerprints = Fingerprints()
        hashes = {k: fingerprints.add(path) for k, path in sources.items()}
        journal.record["input_sha256"] = hashes
        for name, value in expected.items():
            if value is not None and value != hashes[name]:
                raise ValueError(f"Input SHA-256 mismatch for {name}")
        journal.contract({"config": config, "input_sha256": hashes})

        def read(name):
            raw = sources[name].read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[name]:
                raise ValueError(f"Input changed during read: {name}")
            return raw

        district = strict_json_decoder().decode(read("area").decode("utf-8"))
        rings, = geo.polygons(district, study_area=True)
        normalized = _geometry([[_orient(r, inner=i > 0) for i, r in enumerate(rings)]])
        objects, repeats = _parse(read("osm"))
        buildings, audit = _assemble(objects)
        counts = Counter(o["properties"]["role"] for o in buildings["features"])
        if not counts:
            raise ValueError("No supported building or part footprints in export")
        summary = {"objects": dict(Counter(k.split("/")[0] for k in objects)),
                   "repeated_objects": sum(repeats.values()),
                   "unused_objects": len(audit["unused"]), "fragments": len(audit["fragments"]),
                   "features": sum(counts.values()), "roles": dict(sorted(counts.items())),
                   "ambiguous_parts": len(audit["ambiguous"]),
                   "unresolved_parts": len(audit["unresolved"])}
        audit.update(repeats=repeats, counts=summary)
        _publish(journal, fingerprints, buildings, normalized, audit, snapshot_date)
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--osm", type=Path, required=True, help="Local uncompressed .osm file")
    parser.add_argument("--area", type=Path, required=True, help="Bare WGS84 GeoJSON Polygon")
    parser.add_argument("--snapshot-date", required=True, help="Reviewed OSM date YYYY-MM-DD")
    parser.add_argument("--source-ref", required=True, help="Local source identifier")
    parser.add_argument("--osm-sha256", help="Expected SHA-256 of the raw .osm file")
    parser.add_argument("--area-sha256", help="Expected SHA-256 of the raw study area")
    parser.add_argument("--out", type=Path, required=True, help="Fresh private output directory")
    args = parser.parse_args(argv)
    if args.out.expanduser().exists():
        parser.error("Choose a fresh --out directory")
    try:
        with redirect_stdout(sys.stderr):
            summary = run(**vars(args))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"GEO-001a: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
