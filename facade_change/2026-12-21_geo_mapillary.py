"""GEO-003. Bounded Mapillary metadata discovery against a frozen GEO-001 registry."""
from __future__ import annotations

import argparse
import http.client
import importlib
import json
import math
import os
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from .agentic.runner import complete_run
from .history_features import Fingerprints, digest
from .io import sha256, write_json

commons = importlib.import_module(".2026-12-18_geo_commons", __package__)
geo = commons.geo
polygon = geo.geo
utc, instant, decode = commons._utc, commons._instant, commons._json
KIND = "mapillary_candidate_discovery"
HOST = "graph.mapillary.com"
ENDPOINT = "https://" + HOST + "/images"
FIELDS = ["id", "sequence", "captured_at", "geometry", "compass_angle", "camera_type"]
LIMITS = {"padding_m": (30, 1, 100), "limit": (100, 1, 500),
          "max_pages": (3, 1, 10), "max_requests": (100, 0, 1000)}
POLICY = {"endpoint": ENDPOINT, "fields": FIELDS, "bbox_order": "west,south,east,north",
          "coordinate_order": "lon,lat", "cell_degrees": 0.01, "max_queries": 10000,
          "metres_per_degree": 111320, "sequence_gap_seconds": 10,
          "timeout_seconds": 12, "interval_seconds": 1, "retries": 1, "retry_seconds": 3,
          "max_bytes": 2 * 1024 * 1024, "continuation": "after_in_memory_only"}
OUTPUTS = ("query_log.json", "responses.json", "candidates.json", "observations.json",
           "buildings.json", "summary.json")
EXAMPLE_TIME = "2026-12-20T10:00:00Z"


def _settings(options):
    result = dict(POLICY)
    for name, (default, low, high) in LIMITS.items():
        n = options.get(name, default)
        if type(n) is not int or not low <= n <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")
        result[name] = n
    result["tile_overlap_m"] = 2 * result["padding_m"]
    return result


def _parts(row):
    shape = row["geometry"]
    coords = shape["coordinates"]
    return [coords] if shape["type"] == "Polygon" else coords


def _plan(rows, settings):
    """Tile each exterior independently. Holes stay searchable from inside."""
    boxes = defaultdict(set)
    step = settings["cell_degrees"]
    dy = settings["padding_m"] / settings["metres_per_degree"]
    for row in rows:
        for shell, *_ in _parts(row):
            xs, ys = zip(*shell)
            west, south, east, north = min(xs), min(ys), max(xs), max(ys)
            dx = dy / math.cos(math.radians(max(abs(south), abs(north))))
            if west - dx < -180 or east + dx > 180 or south - dy < -90 or north + dy > 90:
                raise ValueError("Padded local bounds cross the antimeridian or a pole")
            nx, ny = math.ceil((east - west) / step), math.ceil((north - south) / step)
            if nx * ny > settings["max_queries"]:
                raise ValueError("Footprint exceeds the local query limit")
            for i in range(nx):
                for j in range(ny):
                    bounds = (west + i * step - dx, south + j * step - dy,
                              min(east, west + (i + 1) * step) + dx,
                              min(north, south + (j + 1) * step) + dy)
                    boxes[tuple(round(v, 9) for v in bounds)].add(row["registry_id"])
                    if len(boxes) > settings["max_queries"]:
                        raise ValueError("Registry exceeds the local query limit")
    return [{"query_id": digest([box, settings]), "bbox": list(box),
             "registry_ids": sorted(keys), "requests": [], "outcome": "not_attempted"}
            for box, keys in sorted(boxes.items())]


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _fields(row, secret=None):
    """Project untrusted replies onto typed values before any persistence or hashing."""
    if not isinstance(row, dict):
        return None
    number = row.get("id")
    if type(number) is int:
        number = str(number)
    if (not isinstance(number, str) or not re.fullmatch("[1-9][0-9]{0,24}", number)
            or (secret and secret in number)):
        return None
    seq = row.get("sequence")
    if isinstance(seq, dict):
        seq = seq.get("id")
    if (not isinstance(seq, str) or not re.fullmatch("[A-Za-z0-9_-]{1,128}", seq)
            or (secret and secret in seq)):
        seq = None
    point = row.get("geometry")
    coords = point.get("coordinates") if isinstance(point, dict) else None
    if (not isinstance(coords, list) or len(coords) != 2 or point.get("type") != "Point"
            or not _number(coords[0], -180, 180) or not _number(coords[1], -90, 90)):
        point = None
    else:
        point = {"type": "Point", "coordinates": coords}
    angle = row.get("compass_angle")
    stamp = row.get("captured_at")
    kind = row.get("camera_type")
    return {"id": number, "sequence": seq,
            "captured_at": stamp if type(stamp) is int and 0 < stamp < 253402300800000 else None,
            "geometry": point,
            "compass_angle": angle if _number(angle, 0, 360) and angle < 360 else None,
            "camera_type": kind if kind in ("perspective", "fisheye", "spherical",
                                            "equirectangular", "panorama") else None}


def _cursor(paging, secret):
    if not isinstance(paging, dict):
        raise ValueError
    if "next" not in paging:
        return None
    url = paging["next"]
    if not isinstance(url, str) or not url.isascii() or not url.isprintable():
        raise ValueError
    parsed = urlsplit(url)
    target = parsed.scheme, parsed.netloc, parsed.path, parsed.fragment
    if target != ("https", HOST, "/images", ""):
        raise ValueError
    after, = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=32)["after"]
    if not re.fullmatch(r"[A-Za-z0-9_.~+/=-]{1,2048}", after) or (secret and secret in after):
        raise ValueError
    return after


def _page(outcome, status=None, received=None):
    return {"received_at": received or commons._now(), "status": status, "outcome": outcome,
            "data": [], "quarantined": 0, "more": False}


def _sanitize(body, status, limit, secret=None, received=None):
    if status != 200:
        return _page("redirect" if 300 <= status < 400 else "http_error", status, received), None
    if len(body) > POLICY["max_bytes"]:
        return _page("too_large", status, received), None
    try:
        obj = decode(body)
    except (ValueError, RecursionError):
        return _page("invalid_json", status, received), None
    if not isinstance(obj, dict) or not isinstance(obj.get("data"), list):
        return _page("invalid_response", status, received), None
    page = _page("ok", status, received)
    for record in obj["data"][:limit]:
        fields = _fields(record, secret)
        if fields is None:
            page["quarantined"] += 1
        else:
            page["data"].append(fields)
    page["data"].sort(key=digest)
    if len(obj["data"]) > limit or "error" in obj or "errors" in obj or page["quarantined"]:
        page["outcome"] = "partial_page"
        return page, None
    try:
        cursor = _cursor(obj.get("paging", {}), secret)
    except (ValueError, KeyError):
        page["outcome"] = "unsafe_continuation"
        return page, None
    page["more"] = cursor is not None
    return page, cursor


class Capture:
    """One fixed HTTPS destination. Never follow a supplied URL or expose transport errors."""

    def __init__(self):
        self.token = os.environ.get("MAPILLARY_ACCESS_TOKEN")
        if not self.token or not re.fullmatch(r"[!-~]{1,4096}", self.token):
            raise ValueError("--capture requires MAPILLARY_ACCESS_TOKEN")
        self.calls = 0

    def __call__(self, params, attempt):
        if self.calls:
            time.sleep(POLICY["retry_seconds" if attempt else "interval_seconds"])
        self.calls += 1
        try:
            timeout = POLICY["timeout_seconds"]
            with closing(http.client.HTTPSConnection(HOST, timeout=timeout)) as conn:
                conn.request("GET", "/images?" + urlencode(params),
                             headers={"Authorization": "OAuth " + self.token,
                                      "Accept": "application/json"})
                reply = conn.getresponse()
                body = reply.read(POLICY["max_bytes"] + 1)
                return _sanitize(body, reply.status, params["limit"], self.token)
        except (TimeoutError, socket.timeout):
            return _page("timeout"), None
        except (OSError, http.client.HTTPException, ValueError, RuntimeError):
            return _page("transport_error"), None


def _example(params, attempt):
    west, south, east, north = map(float, params["bbox"].split(","))
    data = []
    for number, x, y, seq, ms in ((101, .0035, .00295, "B", 0),
                                  (201, .0084, .00095, "C", 0),
                                  (202, .0085, .00095, "C", 2000)):
        if west <= x <= east and south <= y <= north:
            data.append({"id": str(number), "sequence": seq, "camera_type": "perspective",
                         "geometry": {"type": "Point", "coordinates": [x, y]},
                         "captured_at": 1577836800000 + ms, "compass_angle": 0})
    # Repeat the first image at the page boundary for the two-frame sequence.
    response = {"data": data}
    if len(data) > 1 and "after" not in params:
        response = {"data": data[:1], "paging": {"next": ENDPOINT + "?after=second"}}
    return _sanitize(json.dumps(response).encode(), 200, params["limit"], received=EXAMPLE_TIME)


def _save(journal, fingerprints, name, value):
    path = journal.out / name
    write_json(path, value)
    checksum = fingerprints.add(path)
    journal.event("artifact_saved", path=name, sha256=checksum)
    return checksum


def _check_files(root, record, expected):
    files = set()
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError("Symlink in frozen evidence")
        if p.is_file():
            files.add(p.relative_to(root).as_posix())
    if (files != expected | {"run.json"}
            or set(record["artifact_sha256"]) != expected):
        raise ValueError("Missing or extra frozen evidence")


def _check_traffic(record, mode, manifest):
    """The contract retains the original mode, even across several offline replays."""
    config = record["config"]
    replay = config.get("replay")
    capture = mode == "capture" and replay is None
    example = mode == "example" and replay is None
    if ("replay" not in config or digest(config) != record["config_sha256"]
            or config.get("capture") is not capture or config.get("example") is not example
            or (replay is not None and not geo._text(replay))
            or ("replay_run_sha256" in record) != (replay is not None)):
        raise ValueError("Inconsistent HTTP invocation, replay or contract mode")
    attempts = record["summary"].get("requests")
    if (not isinstance(manifest, list) or type(attempts) is not int or attempts != len(manifest)
            or (mode == "plan" and attempts)):
        raise ValueError("Recorded requests disagree with mode or response manifest")
    actual = record.get("actual_http_requests")
    expected = attempts if capture else 0
    if type(actual) is not int or actual != expected:
        raise ValueError(f"Invalid actual_http_requests, expected {expected} for this invocation")


class Replay:
    """Consume exactly the requested sequence of previously sanitized pages."""

    def __init__(self, root, record, mode):
        self.root = root
        self.hashes = record["artifact_sha256"]
        manifest = decode((root / "responses.json").read_bytes())
        _check_traffic(record, mode, manifest)
        expected = {*OUTPUTS, "request.json", "experiment_contract.json", "events.jsonl",
                    ".run.lock"}
        for entry in manifest:
            path = entry["path"]
            if (not re.fullmatch(r"pages/[a-f0-9]{64}\.json", path) or path in expected
                    or self.hashes.get(path) != entry["sha256"]):
                raise ValueError("Repeated or mismatched page in manifest")
            expected.add(path)
        _check_files(root, record, expected)
        self.pending = list(reversed(manifest))

    def read(self, request, limit):
        if not self.pending:
            raise ValueError("Missing frozen request")
        entry = self.pending.pop()
        if any(entry.get(k) != v for k, v in request.items()):
            raise ValueError("Mismatched replay request")
        page = decode((self.root / request["path"]).read_bytes())
        outcomes = {"ok", "timeout", "transport_error", "redirect", "http_error",
                    "too_large", "invalid_json", "invalid_response", "unsafe_continuation",
                    "partial_page", "repeated_cursor"}
        required = {"received_at", "status", "outcome", "data", "quarantined", "more"}
        if (set(page) != required or page["outcome"] not in outcomes
                or utc(page["received_at"]) != page["received_at"]
                or (page["status"] is not None and not _number(page["status"], 100, 599))
                or type(page["more"]) is not bool or type(page["quarantined"]) is not int
                or not 0 <= page["quarantined"] <= limit - len(page["data"])
                or any(not item or _fields(item) != item for item in page["data"])):
            raise ValueError("Invalid frozen page")
        return page


class Client:
    def __init__(self, journal, fingerprints, settings, transport):
        self.journal = journal
        self.fingerprints = fingerprints
        self.settings = settings
        self.transport = transport
        (journal.out / "pages").mkdir()
        self.manifest = []
        self.stopped = None

    def fetch(self, query):
        if self.transport is None:
            return
        settings = self.settings
        params = {"bbox": ",".join(map(str, query["bbox"])), "limit": settings["limit"],
                  "fields": ",".join(FIELDS)}
        seen = set()
        for index in range(settings["max_pages"]):
            for attempt in range(settings["retries"] + 1):
                if self.stopped or len(self.manifest) >= settings["max_requests"]:
                    query["outcome"] = self.stopped or "request_budget"
                    return
                key = digest([query["query_id"], index, attempt])
                entry = {"request_id": key, "query_id": query["query_id"], "page": index,
                         "attempt": attempt, "path": f"pages/{key}.json"}
                if isinstance(self.transport, Replay):
                    page = self.transport.read(entry, settings["limit"])
                else:
                    page, cursor = self.transport(params, attempt)
                    if cursor in seen:
                        page.update(outcome="repeated_cursor", more=False)
                    elif cursor:
                        seen.add(cursor)
                        params["after"] = cursor
                checksum = _save(self.journal, self.fingerprints, entry["path"], page)
                entry.update(sha256=checksum, **{k: v for k, v in page.items() if k != "data"})
                self.manifest.append(entry)
                query["requests"].append(key)
                for fields in page["data"]:
                    yield fields, entry
                if page["status"] in (401, 403, 429, 503) or page["outcome"] in (
                        "redirect", "unsafe_continuation"):
                    self.stopped = "provider_stopped"
                if page["outcome"] == "ok":
                    break
                if (page["outcome"] != "timeout" and page["status"] not in (502, 504)
                        or attempt == settings["retries"]):
                    query["outcome"] = page["outcome"]
                    return
            if not page["more"]:
                query["outcome"] = "complete"
                return
        query["outcome"] = "page_budget"


def _capture_time(ms):
    if ms is None:
        return None
    when = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=ms)
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _discover(client, queries, cutoff):
    images = defaultdict(list)
    for query in queries:
        for fields, entry in client.fetch(query):
            images[fields["id"]].append((fields, entry, query["registry_ids"]))
    candidates = []
    for number, hits in sorted(images.items()):
        variants = {digest(fields): fields for fields, _, _ in hits}
        # Keep each encoding for provenance. Only validated values decide agreement.
        fields = dict(variants[min(variants)])
        conflict = any(v != fields for v in variants.values())
        if conflict:
            # Disagreeing fields remain available in the source records only.
            for name in FIELDS:
                if any(v[name] != fields[name] for v in variants.values()):
                    fields[name] = None
        received = min((entry["received_at"] for _, entry, _ in hits), key=instant)
        captured = _capture_time(fields["captured_at"])
        if conflict:
            reason = "conflicting_metadata"
        elif not captured:
            reason = "unknown_capture"
        elif instant(captured) > instant(received):
            reason = "inconsistent_dates"
        elif instant(received) > instant(cutoff):
            reason = "first_evidence_after_cutoff"
        else:
            reason = "available_by_cutoff"
        refs = [{"request_id": e["request_id"], "query_id": e["query_id"],
                 "registry_ids": ids, "fields_sha256": digest(raw)} for raw, e, ids in hits]
        refs.sort(key=lambda ref: (ref["request_id"], ref["fields_sha256"]))
        candidates.append({
            "provider": "Mapillary", "image_id": number, "sequence_id": fields["sequence"],
            "captured_at": captured, "capture_precision": "millisecond" if captured else None,
            "published_at": None, "first_known_available_at": received,
            "availability_basis": "metadata_response",
            "eligible_by_cutoff": reason == "available_by_cutoff", "reason": reason,
            "camera_position": fields["geometry"] and fields["geometry"]["coordinates"],
            "heading": fields["compass_angle"], "camera_type": fields["camera_type"],
            "conflicting_metadata": conflict,
            "source_fields": [variants[k] for k in sorted(variants)],
            "links": refs, "assigned_registry_id": None, "wall_id": None,
        })
    return candidates


def _courtyards(rows, targets):
    """Index whole-building enclosures on the registry grid. None marks ambiguity."""
    shapes = {row["registry_id"]: polygon.polygons(row["geometry"]) for row in rows}
    holes = [(key, part, ring, hole) for key, polygons in shapes.items()
             for part, rings in enumerate(polygons) for ring, hole in enumerate(rings[1:], 1)]
    contexts = defaultdict(list)
    for key in targets:
        polygons = shapes[key]
        for owner, part, ring, hole in holes:
            if key == owner:
                continue
            # A vertex test alone misses an edge crossing a concave courtyard.
            if any(polygon._boundaries_meet(shell, hole) for shell, *_ in polygons):
                contexts[key].append(None)
                continue
            inside = [polygon._inside(shell[0], hole) for shell, *_ in polygons]
            if any(inside):
                contexts[key].append((owner, part, ring, hole) if all(inside) else None)
    return contexts


def _side(key, part, ring, point, contexts):
    if ring:
        return {"side": "courtyard", "side_reason": "target_inner_ring",
                "courtyard": {"registry_id": key, "part": part, "ring": ring}}
    if not contexts:
        return {"side": "street", "side_reason": "target_exterior"}
    if len(contexts) == 1 and contexts[0] is not None:
        owner, outer_part, inner_ring, hole = contexts[0]
        # A camera need not lie on the OSM grid. Do not snap it across a boundary.
        camera = tuple(Fraction(str(v)) * polygon.SCALE for v in point)
        contact = any(polygon._intersect(a, b, camera, camera) for a, b in polygon._edges(hole))
        if not contact and polygon._inside(camera, hole):
            return {"side": "courtyard", "side_reason": "enclosing_courtyard",
                    "courtyard": {"registry_id": owner, "part": outer_part, "ring": inner_ring}}
    return {"side": "unknown", "side_reason": "uncertain_enclosure"}


def _proximity(row, image, radius, contexts):
    """Local tangent plane. A ray/edge intersection is a review hint only."""
    point = image["camera_position"]
    kind = image["camera_type"]
    heading = image["heading"]
    panorama = kind in ("spherical", "equirectangular", "panorama")
    unknown = {"side": "unknown", "segment": None, "distance_m": None}
    if image["conflicting_metadata"] or point is None:
        return {**unknown, "reason": "conflicting_metadata" if image["conflicting_metadata"]
                else "missing_position"}
    lon, lat = point
    scale = POLICY["metres_per_degree"]
    lon_scale = scale * math.cos(math.radians(lat))
    nearest, hits = math.inf, []
    for part, rings in enumerate(_parts(row)):
        inside = [polygon._inside(point, ring) for ring in rings]
        for r, ring in enumerate(rings):
            facing = inside[r] if r else not inside[0]
            for i, (a, b) in enumerate(zip(ring, ring[1:])):
                x, y = (a[0] - lon) * lon_scale, (a[1] - lat) * scale
                dx, dy = (b[0] - a[0]) * lon_scale, (b[1] - a[1]) * scale
                t = max(0, min(1, -(x * dx + y * dy) / (dx * dx + dy * dy)))
                distance = math.hypot(x + t * dx, y + t * dy)
                nearest = min(nearest, distance)
                if not facing or distance > radius:
                    continue
                if panorama:
                    # Omnidirectional. Report the nearest boundary, independent of yaw.
                    along = distance
                elif heading is not None and kind is not None:
                    ux, uy = math.sin(math.radians(heading)), math.cos(math.radians(heading))
                    cross = ux * dy - uy * dx
                    if abs(cross) < 1e-10:
                        continue
                    along = (x * dy - y * dx) / cross
                    fraction = (x * uy - y * ux) / cross
                    if not (0 < along <= radius and 0 <= fraction <= 1):
                        continue
                else:
                    continue
                hits.append((along, part, r, i))
    if nearest > radius:
        return {**unknown, "reason": "outside_buffer"}
    if nearest < 1e-6:
        return {**unknown, "reason": "on_boundary", "distance_m": 0.0}
    if not hits:
        reason = ("unknown_camera" if not kind else "unknown_heading" if heading is None
                  else "no_forward_intersection")
        return {**unknown, "reason": reason, "distance_m": round(nearest, 3)}
    distance, part, ring, edge = min(hits)
    context = _side(row["registry_id"], part, ring, point, contexts)
    return {**context, "segment": [part, ring, edge], "distance_m": round(distance, 3),
            "reason": "panorama_nearest_boundary" if panorama else "heading_intersection"}


def _observations(key, links, images):
    """Time-adjacent runs of the same segment within a sequence; no ID means singleton."""
    last, groups = {}, []
    ordered = sorted((link for link in links if link["segment"] is not None),
                     key=lambda link: (images[link["image_id"]]["captured_at"] or "",
                                       link["image_id"]))
    for link in ordered:
        number = link["image_id"]
        image = images[number]
        seq, stamp = image["sequence_id"], image["captured_at"]
        previous = last.get(seq) if seq and stamp else None
        gap = (instant(stamp) - previous[0]).total_seconds() if previous else None
        if (previous and previous[1]["segment"] == link["segment"]
                and gap <= POLICY["sequence_gap_seconds"]):
            group = previous[1]
            if group["side"] != link["side"]:
                group["side"] = "unknown"
        else:
            group = {"registry_id": key, "sequence_id": seq, "segment": link["segment"],
                     "side": link["side"], "image_ids": [], "eligible_image_ids": []}
            groups.append(group)
        group["image_ids"].append(number)
        if image["eligible_by_cutoff"]:
            group["eligible_image_ids"].append(number)
        if seq and stamp:
            last[seq] = (instant(stamp), group)
    return groups


def _account(rows, queries, candidates, settings):
    by_building, links = defaultdict(list), defaultdict(list)
    registry = {r["registry_id"]: r for r in rows}
    targets = {key for image in candidates for ref in image["links"]
               for key in ref["registry_ids"]}
    contexts = _courtyards(rows, targets) if targets else {}
    images = {image["image_id"]: image for image in candidates}
    for query in queries:
        for key in query["registry_ids"]:
            by_building[key].append(query)
    for image in candidates:
        reasons = defaultdict(set)
        for ref in image["links"]:
            for key in ref["registry_ids"]:
                reasons[key].add(ref["query_id"])
        for key in sorted(reasons):
            hint = _proximity(registry[key], image, settings["padding_m"], contexts[key])
            eligible = image["eligible_by_cutoff"] and hint["segment"] is not None
            links[key].append({"image_id": image["image_id"], "query_ids": sorted(reasons[key]),
                               "eligible_by_cutoff": eligible, **hint})
    buildings, observations = [], []
    for key in registry:
        plan = by_building[key]
        attempts = sum(len(q["requests"]) for q in plan)
        uncertain = any(link["reason"] in ("conflicting_metadata", "missing_position")
                        for link in links[key])
        incomplete = uncertain or not plan or any(q["outcome"] != "complete" for q in plan)
        nearby = [link for link in links[key] if link["distance_m"] is not None]
        groups = _observations(key, links[key], images)
        observations.extend(groups)
        if not attempts:
            status = "not_searched"
        elif incomplete:
            any_page = any(q["outcome"] == "complete" or q["pages_received"] for q in plan)
            status = "partial" if any_page or links[key] else "source_unavailable"
        else:
            status = "searched_with_matches" if nearby else "searched_no_matches"
        buildings.append({
            "registry_id": key, "addressless": not registry[key]["addresses"],
            "query_ids": [q["query_id"] for q in plan], "requests": attempts,
            "mapillary_status": status, "incomplete": incomplete, "links": links[key],
            "raw_image_ids": [link["image_id"] for link in nearby],
            "eligible_image_ids": sorted(n for g in groups for n in g["eligible_image_ids"]),
            "observations": len(groups),
        })
    return buildings, observations


def _sets(raw, eligible, incomplete, **evidence):
    return {"raw_ids": sorted(raw), "eligible_ids": sorted(eligible),
            "incomplete_ids": sorted(incomplete), **evidence}


def _archive(path, parent, snapshot_sha256, keys, cutoff, fp):
    checksum = fp.add(path)
    doc = decode(path.read_bytes())
    geo._fields(doc, {"schema", "registry_sha256", "snapshot_sha256", "source_sha256",
                      "as_of", "buildings"}, "archive summary")
    if (doc["schema"] != "geo-003-archive-v1" or utc(doc["as_of"]) != cutoff
            or doc["registry_sha256"] != parent["registry_sha256"]
            or doc["snapshot_sha256"] != snapshot_sha256
            or not re.fullmatch("[0-9a-f]{64}", doc["source_sha256"])
            or set(doc["buildings"]) != keys):
        raise ValueError("Archive schema, source, registry IDs, snapshot or cutoff mismatch")
    raw, eligible, incomplete = set(), set(), set()
    for key, row in doc["buildings"].items():
        geo._fields(row, {"complete", "observations"}, "archive building")
        if type(row["complete"]) is not bool or not isinstance(row["observations"], list):
            raise ValueError("Expected archive completeness and observations")
        if not row["complete"]:
            incomplete.add(key)
        for hit in row["observations"]:
            geo._fields(hit, {"id", "captured_at", "available_at"}, "archive observation")
            if not geo._text(hit["id"]):
                raise ValueError("Missing archive evidence ID")
            raw.add(key)
            dates = [instant(utc(hit[k], k)) if hit[k] is not None else None
                     for k in ("captured_at", "available_at")]
            captured, available = dates
            if captured and available:
                if captured > available:
                    raise ValueError("Archive availability predates capture")
                if available <= instant(cutoff):
                    eligible.add(key)
    return _sets(raw, eligible, incomplete, input_sha256=checksum,
                 source_sha256=doc["source_sha256"])


def _commons(root, parent, rows, cutoff, fp):
    record, contract = commons._checked_run(root, commons.KIND, commons.OUTPUTS, fp)
    replay = commons.Replay(root, record)
    expected = {*commons.OUTPUTS, "request.json", "experiment_contract.json", "events.jsonl",
                ".run.lock", "hints.json"}
    expected.update(entry["path"] for entry in replay.pending.values() if entry["path"])
    _check_files(root, record, expected)
    if (contract["parent"] != parent or contract["as_of"] != cutoff
            or record["parent"] != parent or contract["settings"] != commons._settings(
                contract["settings"])
            or record["artifact_sha256"]["hints.json"] != contract["hints_sha256"]):
        raise ValueError("Commons registry, cutoff or settings mismatch")
    queries, _, candidates, buildings, summary = [
        decode((root / name).read_bytes()) for name in commons.OUTPUTS]
    keys = {row["registry_id"] for row in rows}
    if (any(set(query["registry_ids"]) - keys for query in queries)
            or any(set(hit["reasons"]) - keys for hit in candidates)
            or commons._account(rows, queries, candidates) != (buildings, summary)):
        raise ValueError("Inconsistent Commons links or summary")
    raw, eligible, incomplete = set(), set(), set()
    for b in buildings:
        key = b["registry_id"]
        if b["incomplete"]:
            incomplete.add(key)
        if b["links"]:
            raw.add(key)
        if any(link["eligible_by_cutoff"] for link in b["links"]):
            eligible.add(key)
    return _sets(raw, eligible, incomplete, input_sha256=fp.add(root / "run.json"))


def _comparison(keys, sources):
    """A missing or incomplete predecessor can hide overlap with a later source."""
    union, uncertain, result = set(), set(), {}
    all_supplied = True
    total = len(keys)
    for name in ("archive", "commons", "mapillary"):
        source = sources.get(name)
        if source is None:
            all_supplied = False
            uncertain.update(keys)
            result[name] = None
            continue
        eligible = set(source["eligible_ids"])
        new = eligible - union
        lower = new - uncertain
        union.update(eligible)
        uncertain.update(source["incomplete_ids"])
        complete = all_supplied and not uncertain
        result[name] = {
            **source, "raw_count": len(source["raw_ids"]), "observed_count": len(eligible),
            "incomplete_count": len(source["incomplete_ids"]),
            "fraction": len(eligible) / total if total and not source["incomplete_ids"] else None,
            "observed_union_ids": sorted(union), "observed_union_count": len(union),
            "union_fraction": len(union) / total if complete and total else None,
            "new_lower_bound_ids": sorted(lower), "new_ids": sorted(new) if complete else None,
            "new_count": len(new) if complete else None,
        }
    return result


def _summary(queries, manifest, candidates, observations, buildings, baselines):
    keys = {b["registry_id"] for b in buildings}
    source = _sets((b["registry_id"] for b in buildings if b["raw_image_ids"]),
                   (b["registry_id"] for b in buildings if b["eligible_image_ids"]),
                   (b["registry_id"] for b in buildings if b["incomplete"]))
    comparison = _comparison(keys, {**baselines, "mapillary": source})
    eligible = [o for o in observations if o["eligible_image_ids"]]
    # A group may span the courtyard boundary. Count only its eligible frames.
    sides = {b["registry_id"]: {link["side"] for link in b["links"] if link["eligible_by_cutoff"]}
             for b in buildings}
    courts = {key for key, seen in sides.items() if "courtyard" in seen}
    court_only = {key for key, seen in sides.items() if seen == {"courtyard"}}
    added = comparison["mapillary"]["new_ids"]
    new_courts = None if added is None else sorted(set(added) & court_only)
    counts = Counter(b["mapillary_status"] for b in buildings)
    return {
        "scope": "provisional candidate discovery only", "buildings": len(keys),
        "addressless_buildings": sum(b["addressless"] for b in buildings),
        "queries": len(queries), "requests": len(manifest),
        "mapillary_status": {k: counts[k] for k in (*geo.SEARCH, "partial")},
        "incomplete": bool(source["incomplete_ids"]),
        "incomplete_buildings": len(source["incomplete_ids"]),
        "quarantined": sum(r["quarantined"] for r in manifest),
        "distinct_images": len(candidates),
        "available_by_cutoff_images": sum(c["eligible_by_cutoff"] for c in candidates),
        "conflicting_images": sum(c["conflicting_metadata"] for c in candidates),
        "observations": len(observations), "eligible_observations": len(eligible),
        "eligible_courtyard_ids": sorted(courts),
        "eligible_courtyard_only_ids": sorted(court_only),
        "new_courtyard_only_ids": new_courts,
        "comparison": comparison, "verified_photo_coverage": None, "verified_wall_coverage": None,
    }


def _inputs(args, parent, rows, fp):
    cutoff = utc(args.as_of, "--as-of")
    options = {k: getattr(args, k) for k in LIMITS if getattr(args, k) is not None}
    mode = "example" if args.example else "capture" if args.capture else "plan"
    keys = {row["registry_id"] for row in rows}
    if mode == "example" and (not parent["synthetic"] or keys != {
            "osm/relation/10", "osm/way/11", "osm/way/12"}):
        raise ValueError("--example requires the synthetic GEO-001 registry")
    original, replay = {}, None
    source = fp.add(Path(__file__))
    snapshot = fp.add(args.registry_run.expanduser() / "inputs/snapshot.json")
    if args.replay:
        if options:
            raise ValueError("Replay requires frozen settings")
        root = args.replay.expanduser().resolve()
        record, frozen = commons._checked_run(root, KIND, OUTPUTS, fp)
        mode, options = frozen["mode"], frozen["settings"]
        original = frozen["baselines"]
        if (mode not in ("plan", "example", "capture") or frozen["parent"] != parent
                or frozen["as_of"] != cutoff or options != _settings(options)
                or frozen["source_sha256"] != source or record["parent"] != parent
                or frozen["snapshot_sha256"] != snapshot
                or record["input_sha256"] != _digests(parent, snapshot, original)):
            raise ValueError("Frozen registry, source, cutoff, settings or evidence mismatch")
        replay = Replay(root, record, mode)
    baselines = dict(original)
    if args.archive_summary:
        baselines["archive"] = _archive(args.archive_summary.expanduser().resolve(), parent,
                                        snapshot, keys, cutoff, fp)
    if args.commons_run:
        baselines["commons"] = _commons(args.commons_run.expanduser().resolve(), parent,
                                         rows, cutoff, fp)
    if any(baselines[k] != v for k, v in original.items()):
        raise ValueError("Frozen comparison evidence mismatch")
    contract = {"mode": mode, "as_of": cutoff, "parent": parent, "settings": _settings(options),
                "source_sha256": source, "snapshot_sha256": snapshot, "baselines": baselines}
    return contract, replay, original


def _digests(parent, snapshot, baselines):
    return {"registry_run": parent["run_sha256"], "registry": parent["registry_sha256"],
            "area": parent["snapshot"]["area_sha256"], "snapshot": snapshot,
            **{name: value["input_sha256"] for name, value in baselines.items()}}


def run(args):
    config = {k: str(v.expanduser().resolve()) if isinstance(v, Path) else v
              for k, v in vars(args).items() if k != "out"}
    journal = geo.RunStore(args.out, config)
    journal.record.update(kind=KIND, actual_http_requests=0)
    try:
        fp = Fingerprints()
        parent, rows = commons._registry(args.registry_run.expanduser().resolve(), fp)
        contract, replay, original = _inputs(args, parent, rows, fp)
        baselines = contract["baselines"]
        hashes = _digests(parent, contract["snapshot_sha256"], baselines)
        journal.record.update(parent=parent, input_sha256=hashes)
        if replay:
            journal.record["replay_run_sha256"] = fp.add(replay.root / "run.json")
        journal.contract(contract)
        settings = contract["settings"]
        queries = _plan(rows, settings)
        transport = replay if contract["mode"] != "plan" else None
        if args.example:
            transport = _example
        elif args.capture:
            transport = Capture()
        client = Client(journal, fp, settings, transport)
        candidates = _discover(client, queries, contract["as_of"])
        if isinstance(transport, Capture):
            journal.record["actual_http_requests"] = transport.calls
        pages = Counter(e["query_id"] for e in client.manifest if e["outcome"] == "ok")
        for query in queries:
            query["pages_received"] = pages[query["query_id"]]
        buildings, observations = _account(rows, queries, candidates, settings)
        evidence = (queries, client.manifest, candidates, observations, buildings)
        if replay:
            if replay.pending:
                raise ValueError("Extra requests in frozen manifest")
            # A comparison may add a missing baseline only after reproducing the old result.
            frozen = (*evidence, _summary(*evidence, original))
            for name, value in zip(OUTPUTS, frozen):
                if decode((replay.root / name).read_bytes()) != value:
                    raise ValueError(f"Recomputed evidence differs from frozen {name}")
        summary = _summary(*evidence, baselines)
        for name, value in zip(OUTPUTS, (*evidence, summary)):
            checksum = _save(journal, fp, name, value)
            if replay and (name != "summary.json" or original == baselines):
                if checksum != replay.hashes[name]:
                    raise ValueError(f"Replay byte mismatch for {name}")
        fp.verify()
        complete_run(journal, "completed", summary=summary)
        return {**summary, "actual_http_requests": journal.record["actual_http_requests"]}
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registry-run", required=True, type=Path)
    parser.add_argument("--as-of", required=True, help="ISO timestamp with time zone")
    parser.add_argument("--out", type=Path, required=True, help="Fresh private output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", action="store_true", help="Generated metadata only")
    mode.add_argument("--replay", type=Path, help="Offline replay of sanitized pages")
    mode.add_argument("--capture", action="store_true", help="Authorized metadata GETs only")
    parser.add_argument("--archive-summary", type=Path)
    parser.add_argument("--commons-run", type=Path)
    for name, (default, low, high) in LIMITS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            help=f"{low}..{high}, default {default}")
    args = parser.parse_args(argv)
    out = args.out.expanduser().resolve()
    for source in (args.registry_run, args.replay, args.commons_run, args.archive_summary):
        if source and out.is_relative_to(source.expanduser().resolve()):
            parser.error("Keep --out separate from inputs")
    if out.exists():
        parser.error("Choose a fresh --out directory")
    try:
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
        parser.exit(1, f"GEO-003: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
