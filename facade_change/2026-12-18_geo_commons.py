"""GEO-002: bounded Commons file discovery for review, offline unless --capture."""
from __future__ import annotations

import argparse
import calendar
import hashlib
import http.client
import importlib
import json
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from .agentic.runner import complete_run
from .history_features import Fingerprints, _inside, digest
from .io import sha256, strict_json_decoder, write_json

geo = importlib.import_module(".2026-12-17_geo_import", __package__)
KIND = "commons_candidate_discovery"
ENDPOINT = "https://commons.wikimedia.org/w/api.php"
BASE = {"action": "query", "format": "json", "formatversion": 2, "maxlag": 5}
LIMITS = {"radius": (100, 10, 10000), "limit": (10, 1, 50),
          "max_pages": (3, 1, 10), "max_requests": (100, 0, 1000)}
POLICY = {"endpoint": ENDPOINT, "namespace": 6, "point": "exterior_bbox_midpoint",
          "timeout_seconds": 15, "interval_seconds": 1, "retries": 1,
          "retry_seconds": 5, "max_bytes": 4 * 1024 * 1024}
OUTPUTS = ("query_log.json", "responses.json", "candidates.json", "buildings.json",
           "summary.json")
EXAMPLE_TIME = "2026-12-18T10:00:00Z"


def _json(raw):
    return strict_json_decoder().decode(raw.decode("utf-8"))


def _utc(value, field="timestamp"):
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)", value):
        raise ValueError(f"Expected an ISO timestamp with time zone for {field}")
    if not value.endswith("Z"):
        # datetime can silently carry excess offset minutes into the hour.
        hours, minutes = map(int, value[-5:].split(":"))
        if hours > 23 or minutes > 59:
            raise ValueError(f"Invalid UTC offset {value[-6:]} for {field} "
                             "(hours 00–23, minutes 00–59)")
    try:
        fmt = "%Y-%m-%dT%H:%M:%S" + (".%f" if "." in value else "") + "%z"
        instant = datetime.strptime(value, fmt).astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid ISO timestamp for {field}") from exc
    return instant.isoformat().replace("+00:00", "Z")


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _checked_run(root, kind, outputs, fingerprints):
    """Check the RunStore ledger against the same bytes that we will consume."""
    run_path = _inside(root, "run.json")
    fingerprints.add(run_path)
    record = _json(run_path.read_bytes())
    if (record.get("kind") != kind or record.get("status") != "completed"
            or not record.get("run_id") or not record.get("finished_utc")):
        raise ValueError(f"Expected a completed {kind} run")
    hashes = record["artifact_sha256"]
    required = {"events.jsonl", "request.json", "experiment_contract.json", *outputs}
    if not required <= hashes.keys():
        raise ValueError("Missing required artifact hashes")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Missing SHA-256 for {name}")
        fingerprints.add(_inside(root, name), expected)
    config = _json((root / "request.json").read_bytes())
    if config != record["config"] or digest(config) != record["config_sha256"]:
        raise ValueError("Run configuration mismatch")
    events = [_json(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
    for seq, event in enumerate(events, 1):
        if (event.get("run_id") != record["run_id"] or event.get("sequence") != seq
                or event.get("event_id") != f"{record['run_id']}:{seq}"
                or event.get("config_sha256") != record["config_sha256"]):
            raise ValueError("Run event provenance mismatch")
    summary = _json((root / "summary.json").read_bytes())
    if (not events or events[-1].get("event_type") != "completed"
            or events[-1].get("summary") != summary or record["summary"] != summary):
        raise ValueError("Missing or inconsistent terminal event")
    if not any(e["event_type"] == "preflight_verified" and
               e["contract_sha256"] == hashes["experiment_contract.json"] for e in events):
        raise ValueError("Missing verified experiment contract")
    saved = {e["path"]: e["sha256"] for e in events if e["event_type"] == "artifact_saved"}
    if any(saved.get(name) != hashes[name] for name in outputs):
        raise ValueError("Artifact event hash mismatch")
    return record, _json((root / "experiment_contract.json").read_bytes())


def _registry(root, fingerprints):
    record, contract = _checked_run(root, "osm_building_registry",
                                    ("registry.json", "accounting.json", "summary.json"),
                                    fingerprints)
    hashes = record["artifact_sha256"]
    inputs = {"area": "area.geojson", "buildings": "buildings.geojson",
              "snapshot": "snapshot.json"}
    if "split" in record["input_sha256"]:
        inputs["split"] = "split.json"
    checked = {key: hashes["inputs/" + name] for key, name in inputs.items()}
    snapshot = _json((root / "inputs/snapshot.json").read_bytes())
    geo._validate_snapshot(snapshot, checked)
    if (contract != {"config": record["config"], "snapshot": snapshot, "input_sha256": checked}
            or record["snapshot"] != snapshot or record["input_sha256"] != checked
            or record["config"]["profile"] != "geo-001-v1"):
        raise ValueError("GEO-001 source snapshot mismatch")
    rows = _json((root / "registry.json").read_bytes())
    if (len(rows) != record["summary"]["eligible_buildings"]
            or len({r["registry_id"] for r in rows}) != len(rows)):
        raise ValueError("Inconsistent register denominator or duplicate registry_id")
    parent = {"run_id": record["run_id"], "run_sha256": fingerprints.add(root / "run.json"),
              "registry_sha256": hashes["registry.json"], "snapshot": snapshot,
              "synthetic": record["config"]["synthetic"]}
    return parent, sorted(rows, key=lambda r: r["registry_id"])


def _point(geometry):
    """One search centre for all exterior rings, in API latitude|longitude order."""
    shapes = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        shapes = [shapes]
    lon, lat = zip(*(p for polygon in shapes for p in polygon[0]))
    return f"{(min(lat) + max(lat)) / 2:.8f}|{(min(lon) + max(lon)) / 2:.8f}"


def _page_id(number):
    return type(number) is int and number > 0


def _hints(hints, rows):
    if not isinstance(hints, dict) or hints.keys() - {r["registry_id"] for r in rows}:
        raise ValueError("Hints must be keyed by known registry IDs")
    evidence = defaultdict(list)
    for hint in hints.values():
        geo._fields(hint, set(), "hint", {"categories", "titles", "page_ids", "availability"})
        if any(not isinstance(v, list) for v in hint.values()):
            raise ValueError("Hint fields must be arrays")
        for field, prefix in (("categories", "Category:"), ("titles", "File:")):
            for title in hint.get(field, []):
                if (not isinstance(title, str) or not title.startswith(prefix)
                        or not title[len(prefix):].strip() or "|" in title
                        or not title.isprintable()):
                    raise ValueError(f"Expected a single {prefix} title")
        ids = hint.get("page_ids", [])
        if not all(map(_page_id, ids)):
            raise ValueError("Expected positive integer Commons page IDs")
        for item in hint.get("availability", []):
            geo._fields(item, {"page_id", "sha1", "version_timestamp", "available_at",
                               "source"}, "documented snapshot")
            if (not _page_id(item["page_id"]) or item["page_id"] not in ids
                    or not geo._text(item["source"]) or not _valid_sha1(item["sha1"])):
                raise ValueError("Availability needs a hinted page, SHA-1 and source")
            version = _utc(item["version_timestamp"], "availability.version_timestamp")
            available = _utc(item["available_at"], "availability.available_at")
            if _instant(available) < _instant(version):
                raise ValueError("Availability cannot predate the documented file version")
            evidence[item["page_id"]].append({**item, "version_timestamp": version,
                                               "available_at": available})
    return evidence


def _query(kind, basis, owners, **params):
    params = {**BASE, **params}
    return {"query_id": digest(params), "kind": kind, "basis": basis,
            "registry_ids": sorted(owners), "params": params, "requests": [],
            "outcome": "not_attempted"}


def _plan(rows, hints, settings):
    queries = {}

    def add(kind, value, **params):
        q = _query(kind, value, [], **params)
        queries.setdefault(q["query_id"], q)["registry_ids"].append(key)

    limit = settings["limit"]
    for row in rows:
        key = row["registry_id"]
        hint = hints.get(key, {})
        for address in sorted(set(row["addresses"])):
            add("search", address, list="search", srnamespace=6, srsearch=address,
                srlimit=limit, srprop="")
        for category in sorted(set(hint.get("categories", []))):
            add("categorymembers", category, list="categorymembers", cmnamespace=6,
                cmtitle=category, cmlimit=limit)
        point = _point(row["geometry"])
        add("geosearch", point, list="geosearch", gsnamespace=6, gscoord=point,
            gsradius=settings["radius"], gslimit=limit)
        for number in sorted(set(hint.get("page_ids", []))):
            add("page_id", number, prop="info", pageids=number)
        for title in sorted(set(hint.get("titles", []))):
            add("title", title, prop="info", titles=title, redirects=1)
    return list(queries.values())


def _metadata_query(page_id, owners):
    return _query("imageinfo", page_id, owners, pageids=page_id, prop="imageinfo|coordinates",
                  iiprop="timestamp|sha1|url|user|metadata|extmetadata", iilimit=1,
                  iiextmetadatalanguage="en")


@dataclass(frozen=True)
class Reply:
    body: bytes | None
    received_at: str
    status: int | None = 200
    error: str | None = None
    retry_after: str | None = None


class Capture:
    """Serial GETs to a single host. No redirects, authentication or media access."""

    def __init__(self, user_agent):
        if (not user_agent or not user_agent.isascii() or not user_agent.isprintable()
                or not re.search(r"\S+/\S+ .*(?:https?://\S+|\S+@\S+)", user_agent)):
            raise ValueError("--capture needs an identifying User-Agent with version and contact")
        self.user_agent = user_agent
        self.first = True

    def __call__(self, params, request_id, attempt):
        if not self.first:
            time.sleep(POLICY["retry_seconds" if attempt else "interval_seconds"])
        self.first = False
        api = urlsplit(ENDPOINT)
        conn = http.client.HTTPSConnection(api.hostname, timeout=POLICY["timeout_seconds"])
        try:
            conn.request("GET", api.path + "?" + urlencode(params),
                         headers={"User-Agent": self.user_agent, "Accept": "application/json"})
            response = conn.getresponse()
            body = response.read(POLICY["max_bytes"] + 1)
            error = "response_too_large" if len(body) > POLICY["max_bytes"] else None
            return Reply(body, _now(), response.status, error, response.getheader("Retry-After"))
        except (TimeoutError, socket.timeout):
            return Reply(None, _now(), None, "timeout")
        except (OSError, http.client.HTTPException):
            return Reply(None, _now(), None, "transport_error")
        finally:
            conn.close()


class Replay:
    """Lookup only in a previously verified run. A miss is a broken snapshot."""

    def __init__(self, root, record):
        self.root = root
        self.pending = {}
        for entry in _json((root / "responses.json").read_bytes()):
            key = entry["request_id"]
            path = entry["path"]
            if path is not None:
                if (path != f"raw/{key}.body" or not entry["sha256"]
                        or record["artifact_sha256"].get(path) != entry["sha256"]):
                    raise ValueError("Response hash or path mismatch")
            if key in self.pending:
                raise ValueError("Repeated request in frozen manifest")
            self.pending[key] = entry

    def __call__(self, params, request_id, attempt):
        entry = self.pending.pop(request_id, None)
        if entry is None or entry["params"] != params or entry["attempt"] != attempt:
            raise ValueError("Missing or mismatched frozen request")
        path = entry["path"]
        body = _inside(self.root, path).read_bytes() if path is not None else None
        if body is not None and hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise ValueError("Frozen response bytes changed")
        return Reply(body, entry["received_at"], entry["status"], entry["error"],
                     entry["retry_after"])


def _decode(reply):
    if reply.error:
        return reply.error, {}
    if reply.status != 200:
        return f"http_{reply.status}", {}
    try:
        data = _json(reply.body)
    except ValueError:
        return "invalid_json", {}
    if not isinstance(data, dict):
        return "invalid_response", {}
    if "error" in data or "errors" in data:
        error = data.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        return "api_error:" + str(code or "unknown"), data
    return "ok", data


def _files(query, data):
    """Salvage valid rows on a partial page without claiming a negative."""
    kind = query["kind"]
    field = query["params"].get("list", "pages")
    block = data.get("query")
    if not isinstance(block, dict) or not isinstance(block.get(field), list):
        return [], "missing_page"
    rows = block[field]
    problem = "api_warning" if data.get("warnings") else None
    if field == "pages" and len(rows) != 1:
        return [], "missing_page"
    valid = []
    for row in rows:
        if (not isinstance(row, dict) or "missing" in row or "invalid" in row
                or row.get("ns") != 6 or not _page_id(row.get("pageid"))
                or not geo._text(row.get("title"))
                or (kind in ("page_id", "imageinfo") and row["pageid"] != query["basis"])):
            problem = "missing_page"
        elif kind == "imageinfo" and (
                not isinstance(row.get("imageinfo"), list) or not row["imageinfo"]
                or not all(isinstance(i, dict) and i for i in row["imageinfo"])):
            problem = "missing_imageinfo"
        else:
            valid.append(row)
    return valid, problem


class Client:
    def __init__(self, transport, settings, out):
        self.transport = transport
        self.settings = settings
        self.raw = out / "raw"
        self.raw.mkdir()
        self.manifest = []
        self.stopped = None

    def _request(self, query, params):
        for attempt in range(POLICY["retries"] + 1):
            if self.stopped or len(self.manifest) >= self.settings["max_requests"]:
                query["outcome"] = self.stopped or "request_budget"
                return None, None
            key = digest([params, attempt])
            reply = self.transport(params, key, attempt)
            entry = {"query_id": query["query_id"], "request_id": key,
                     "params": params, "attempt": attempt, "received_at": reply.received_at,
                     "status": reply.status, "error": reply.error,
                     "retry_after": reply.retry_after, "path": None, "sha256": None}
            if reply.body is not None:
                path = self.raw / (key + ".body")
                with path.open("xb") as stream:
                    stream.write(reply.body)
                entry.update(path="raw/" + path.name,
                             sha256=hashlib.sha256(reply.body).hexdigest())
            outcome, data = _decode(reply)
            entry.update(outcome=outcome, continuation=data.get("continue"))
            query["requests"].append(key)
            self.manifest.append(entry)
            if (reply.retry_after is not None or reply.status in (429, 503)
                    or outcome in ("api_error:maxlag", "api_error:ratelimited")):
                self.stopped = "throttled"
            if outcome == "ok":
                return data, entry
            if outcome not in ("timeout", "http_502", "http_504") or self.stopped:
                break
        query["outcome"] = outcome
        return None, None

    def fetch(self, query):
        params = query["params"]
        seen = set()
        hits = []
        if self.transport is None:
            return hits
        for _ in range(self.settings["max_pages"]):
            data, entry = self._request(query, params)
            if data is None:
                break
            records, problem = _files(query, data)
            hits.extend((row, entry) for row in records)
            if problem:
                entry["outcome"] = query["outcome"] = problem
                break
            if "continue" not in data:
                query["outcome"] = "complete"
                break
            token = data["continue"]
            # Do not let an opaque cursor replace the action, scope or file selector.
            permitted = {"search": {"sroffset"}, "categorymembers": {"cmcontinue"},
                         "geosearch": {"gscontinue"}, "imageinfo": {"iicontinue", "cocontinue"}}
            keys = permitted.get(query["kind"], set())
            if (not isinstance(token, dict) or not token.keys() & keys
                    or token.keys() - keys - {"continue"}
                    or any(type(v) not in (str, int) for v in token.values())):
                query["outcome"] = "invalid_continuation"
                break
            marker = digest(token)
            if marker in seen:
                query["outcome"] = "repeated_continuation"
                break
            seen.add(marker)
            params = {**query["params"], **token}
        else:
            query["outcome"] = "page_budget"
        return hits


def _instant(utc):
    return datetime.fromisoformat(utc.replace("Z", "+00:00"))


def _valid_sha1(value):
    return isinstance(value, str) and re.fullmatch("[a-fA-F0-9]{40}", value) is not None


def _date_range(raw, source, warnings):
    """Retain coarse dates as intervals. Never impute a date from another field."""
    result = {"raw": raw, "source": source, "precision": "unknown", "start": None, "end": None}
    if raw is None:
        return result
    try:
        if not isinstance(raw, str):
            raise ValueError
        if re.fullmatch(r"\d{4}", raw):
            start, end = date(int(raw), 1, 1), date(int(raw), 12, 31)
            precision = "year"
        elif re.fullmatch(r"\d{4}-\d{2}", raw):
            start = date.fromisoformat(raw + "-01")
            end = start.replace(day=calendar.monthrange(start.year, start.month)[1])
            precision = "month"
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            start = end = date.fromisoformat(raw)
            precision = "day"
        else:
            instant = _utc(raw)
            return {**result, "precision": "timestamp", "start": instant, "end": instant}
        result.update(start=start.isoformat(), end=end.isoformat(), precision=precision)
    except (ValueError, OverflowError):
        warnings.add("unsupported_date:" + source)
    return result


def _revision(page_id, info):
    """Normalize valid revision evidence without changing the reported values."""
    try:
        stamp = _utc(info.get("timestamp"))
    except ValueError:
        stamp = None
    if stamp is not None and _valid_sha1(info.get("sha1")):
        return {"page_id": page_id, "timestamp": stamp, "sha1": info["sha1"].lower()}
    # Different malformed records must not share an all-null identity.
    return {"page_id": page_id, "unconfirmed": info}


def _availability(revision, evidence, observed, cutoff, warnings):
    """A dated public snapshot must bind this exact page, revision time and SHA-1."""
    if "unconfirmed" in revision or _instant(revision["timestamp"]) > _instant(observed):
        warnings.add("unconfirmed_file_version")
        return {"first_known_available_at": None, "basis": None, "source": None,
                "eligible_by_cutoff": False, "reason": "unconfirmed_version"}
    known, source, basis = observed, "imageinfo", "collection_time"
    for proof in sorted(evidence.get(revision["page_id"], []), key=digest):
        if (proof["version_timestamp"] != revision["timestamp"]
                or proof["sha1"].lower() != revision["sha1"]
                or _instant(proof["available_at"]) > _instant(observed)):
            warnings.add("inapplicable_availability_hint")
        elif _instant(proof["available_at"]) <= _instant(known):
            known, source = proof["available_at"], proof["source"]
            basis = "documented_archive_snapshot"
    eligible = _instant(known) <= _instant(cutoff)
    return {"first_known_available_at": known, "basis": basis, "source": source,
            "eligible_by_cutoff": eligible, "reason": "available_by_cutoff" if eligible
            else "first_evidence_after_cutoff"}


def _candidate(candidate_id, versions, reasons, aliases, locations, evidence, cutoff):
    # Same file revision can be reported more than once. Pick deterministically
    # and retain every request reference, including conflicting metadata.
    def representative_key(record):
        page, info, entry = record
        return (_instant(entry["received_at"]), digest(info), page["title"],
                digest(page.get("coordinates")), entry["request_id"])

    page, info, entry = min(versions, key=representative_key)
    observed = entry["received_at"]
    warnings = {r["outcome"] for _, _, r in versions if r["outcome"] != "ok"}
    metadata = {digest({k: v for k, v in i.items() if k not in ("timestamp", "sha1")})
                for _, i, _ in versions}
    if len(metadata) > 1:
        warnings.add("conflicting_metadata")
    ext = info.get("extmetadata")
    ext = ext if isinstance(ext, dict) else {}

    def field(name):
        value = ext.get(name)
        return value.get("value") if isinstance(value, dict) else None

    author, license_name = field("Artist"), field("LicenseShortName") or field("License")
    for key, value in (("author", author), ("license", license_name),
                       ("license_url", field("LicenseUrl")),
                       ("page_url", info.get("descriptionurl")),
                       ("media_url", info.get("url"))):
        if not geo._text(value):
            warnings.add("missing_" + key)
    raw, source = field("DateTimeOriginal"), "extmetadata.DateTimeOriginal"
    if raw is None and isinstance(info.get("metadata"), list):
        source = "metadata.DateTimeOriginal"
        raw = next((v.get("value") for v in info["metadata"] if isinstance(v, dict)
                    and v.get("name") == "DateTimeOriginal"), None)
    capture = _date_range(raw, source if raw is not None else None, warnings)
    publication = _date_range(field("PublicationDate"), "extmetadata.PublicationDate", warnings)
    revision = _revision(page["pageid"], info)
    available = _availability(revision, evidence, observed, cutoff, warnings)
    return {
        "candidate_id": candidate_id,
        "page_id": page["pageid"], "title": page["title"],
        "aliases": sorted(aliases | {p["title"] for p, _, _ in versions}),
        "source_page_url": info.get("descriptionurl"), "media_url": info.get("url"),
        "reported_sha1": info.get("sha1"), "media_sha256": None,
        "author": author, "credit": field("Credit"), "attribution": field("Attribution"),
        "attribution_required": field("AttributionRequired"), "license_name": license_name,
        "license_url": field("LicenseUrl"), "usage_terms": field("UsageTerms"),
        "metadata_untrusted": True, "rights_verified": False,
        "coordinates": {"gps_latitude": field("GPSLatitude"),
                        "gps_longitude": field("GPSLongitude"),
                        "page": sorted(page.get("coordinates") or [], key=digest),
                        "geosearch": sorted(locations, key=digest)},
        "capture_date": capture, "publication_date": publication,
        "raw_datetime": field("DateTime"), "version_timestamp": info.get("timestamp"),
        "collected_at": observed, "metadata_observed_at": observed, "availability": available,
        "metadata_known_by_cutoff": _instant(observed) <= _instant(cutoff),
        "metadata_requests": sorted({r["request_id"] for _, _, r in versions}),
        "reasons": {k: sorted(v) for k, v in sorted(reasons.items())},
        "ambiguous": len(reasons) > 1, "identity_status": "unresolved",
        "assigned_registry_id": None, "wall_id": None, "warnings": sorted(warnings),
    }


def _discover(client, queries, evidence, cutoff):
    reasons = defaultdict(lambda: defaultdict(set))
    aliases, locations = defaultdict(set), defaultdict(list)
    metadata, versions = {}, defaultdict(lambda: defaultdict(list))
    for q in queries:
        hits = client.fetch(q)
        q["page_ids"] = sorted({hit["pageid"] for hit, _ in hits})
        for hit, _ in hits:
            number = hit["pageid"]
            for key in q["registry_ids"]:
                reasons[number][key].add(q["query_id"])
            aliases[number].add(hit["title"])
            if q["kind"] == "title":
                aliases[number].add(q["basis"])
            if q["kind"] == "geosearch":
                locations[number].append({"query_id": q["query_id"], "lat": hit.get("lat"),
                                          "lon": hit.get("lon"), "dist": hit.get("dist")})

        # Resolve each page on its first hit, before later queries use the
        # remaining budget. Further hits add reasons without another lookup.
        for number in q["page_ids"]:
            if number in metadata:
                continue
            metadata[number] = _metadata_query(number, reasons[number])
            for page, entry in client.fetch(metadata[number]):
                for info in page["imageinfo"]:
                    candidate_id = f"commons/{number}/" + digest(_revision(number, info))
                    versions[number][candidate_id].append((page, info, entry))

    candidates = []
    for number, owners in sorted(reasons.items()):
        metadata[number]["registry_ids"] = sorted(owners)
        queries.append(metadata[number])
        for candidate_id, group in sorted(versions[number].items()):
            candidates.append(_candidate(candidate_id, group, owners, aliases[number],
                                         locations[number], evidence, cutoff))
    return candidates


def _account(rows, queries, candidates):
    per_building, links = defaultdict(list), defaultdict(list)
    for query in queries:
        for key in query["registry_ids"]:
            per_building[key].append(query)
    for candidate in candidates:
        for key, why in candidate["reasons"].items():
            eligible = candidate["availability"]["eligible_by_cutoff"]
            links[key].append({"candidate_id": candidate["candidate_id"], "query_ids": why,
                               "eligible_by_cutoff": eligible})
    buildings = []
    for row in rows:
        key = row["registry_id"]
        plan = per_building[key]
        attempts = sum(len(q["requests"]) for q in plan)
        incomplete = not plan or any(q["outcome"] != "complete" for q in plan)
        if not attempts:
            status = "not_searched"
        elif links[key]:
            status = "searched_with_matches"
        elif incomplete:
            status = "source_unavailable"
        else:
            status = "searched_no_matches"
        buildings.append({**row, "commons_status": status, "incomplete": incomplete,
                          "requests": attempts, "query_ids": [q["query_id"] for q in plan],
                          "links": links[key]})
    total = len(buildings)
    found = sum(bool(b["links"]) for b in buildings)
    historical = sum(any(link["eligible_by_cutoff"] for link in b["links"]) for b in buildings)
    incomplete = sum(b["incomplete"] for b in buildings)
    counts = Counter(b["commons_status"] for b in buildings)
    summary = {
        "scope": "Commons candidate discovery for review", "buildings": total,
        "incomplete_buildings": incomplete, "incomplete": bool(incomplete),
        "commons_status": {k: counts[k] for k in geo.SEARCH},
        "queries": len(queries), "requests": sum(len(q["requests"]) for q in queries),
        "observed_file_pages": len({p for q in queries for p in q.get("page_ids", [])}),
        "distinct_files": len({c["page_id"] for c in candidates}),
        "candidate_versions": len(candidates),
        "ambiguous_versions": sum(c["ambiguous"] for c in candidates),
        "buildings_with_candidates": found, "buildings_with_available_candidates": historical,
        "discovery_fraction": found / total if total and not incomplete else None,
        "available_by_cutoff_fraction": historical / total if total and not incomplete else None,
        "verified_photo_coverage": None, "verified_wall_coverage": None,
    }
    return buildings, summary


# The synthetic version is documented independently of the later collection.
EXAMPLE_HINTS = {"osm/relation/10": {
    "categories": ["Category:Synthetic corner"], "page_ids": [101],
    "availability": [{"page_id": 101, "sha1": "a" * 40,
                      "version_timestamp": "2021-05-01T08:00:00Z",
                      "available_at": "2021-06-01T10:00:00Z",
                      "source": "Synthetic archive snapshot of A, entry 1"}],
}}


def _example(params, request_id, attempt):
    a = {"pageid": 101, "ns": 6, "title": "File:Synthetic A.jpg"}
    b = {"pageid": 202, "ns": 6, "title": "File:Synthetic B.jpg"}
    data = {}
    if params.get("list") == "search":
        rows = [a] if params["srsearch"] in ("First St 1", "Second St 2") else []
        data["query"] = {"search": rows}
    elif params.get("list") == "geosearch":
        hit = {**b, "lat": 0.00351, "lon": 0.00352, "dist": 2.5}
        rows = [hit] if params["gscoord"] == "0.00350000|0.00350000" else []
        data["query"] = {"geosearch": rows}
    elif params.get("list") == "categorymembers":
        if "cmcontinue" not in params:
            data["continue"] = {"continue": "-||", "cmcontinue": "file|fixture|101"}
            data["query"] = {"categorymembers": []}
        else:
            data["query"] = {"categorymembers": [a]}
    else:
        page = {101: a, 202: b}.get(params.get("pageids"))
        if "titles" in params:
            page = a if params["titles"] == "File:Alias A.jpg" else None
        if not page:
            page = {"ns": 6, "missing": True}
        elif "imageinfo" in params["prop"]:
            first = page == a
            fields = {"DateTimeOriginal": "2018-03-05" if first else "2019"}
            if first:
                fields.update(Artist="<span>Author A</span>", Credit="Synthetic credit",
                              LicenseShortName="Example only", Attribution="Example A",
                              LicenseUrl="https://example.invalid/terms", PublicationDate="2020")
            page["imageinfo"] = [{
                "sha1": ("a" if first else "b") * 40,
                "timestamp": "2021-05-01T08:00:00Z" if first else "2026-12-18T06:00:00Z",
                "descriptionurl": "https://example.invalid/" + page["title"].replace(" ", "_"),
                "url": f"https://example.invalid/{page['pageid']}.jpg",
                "extmetadata": {k: {"value": v, "source": "fixture"} for k, v in fields.items()},
            }]
        data["query"] = {"pages": [page]}
    return Reply(json.dumps(data, sort_keys=True).encode(), EXAMPLE_TIME)


def _settings(options):
    settings = dict(POLICY)
    for key, (default, low, high) in LIMITS.items():
        value = options.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be in [{low}, {high}]")
        settings[key] = value
    return settings


def _inputs(args, parent, rows, fingerprints):
    as_of = _utc(args.as_of, "--as-of")
    options = {k: getattr(args, k) for k in LIMITS if getattr(args, k) is not None}
    if args.replay:
        if options or args.hints:
            raise ValueError("Replay uses the frozen hints and settings")
        root = args.replay.expanduser().resolve()
        record, contract = _checked_run(root, KIND, OUTPUTS, fingerprints)
        hints = (root / "hints.json").read_bytes()
        if (contract["parent"] != parent or contract["as_of"] != as_of
                or contract["settings"] != _settings(contract["settings"])
                or record["artifact_sha256"].get("hints.json") != contract["hints_sha256"]
                or contract["hints_sha256"] != hashlib.sha256(hints).hexdigest()):
            raise ValueError("Frozen parent, cutoff, settings or hints mismatch")
        transport = Replay(root, record) if contract["mode"] != "plan" else None
        return contract, hints, transport

    settings = _settings(options)
    if args.example:
        if not parent["synthetic"] or {b["registry_id"] for b in rows} != {
                "osm/relation/10", "osm/way/11", "osm/way/12"}:
            raise ValueError("--example requires the synthetic GEO-001 register")
        mode, transport = "example", _example
    elif args.capture:
        mode, transport = "capture", Capture(args.user_agent)
    else:
        mode, transport = "plan", None
    if args.hints:
        path = args.hints.expanduser().resolve()
        fingerprints.add(path)
        hints = path.read_bytes()
    else:
        hints = json.dumps(EXAMPLE_HINTS if args.example else {}, sort_keys=True).encode()
    collected_at = EXAMPLE_TIME if args.example else (_now() if args.capture else None)
    contract = {"parent": parent, "mode": mode, "as_of": as_of, "settings": settings,
                "collected_at": collected_at,
                "hints_sha256": hashlib.sha256(hints).hexdigest(), "user_agent": args.user_agent}
    return contract, hints, transport


def run(args):
    config = {key: str(v.expanduser().resolve()) if isinstance(v, Path) else v
              for key, v in vars(args).items() if key != "out"}
    journal = geo.RunStore(args.out, config)
    journal.record["kind"] = KIND
    try:
        write_json(journal.out / "run.json", journal.record)
        fingerprints = Fingerprints()
        parent, rows = _registry(args.registry_run.expanduser().resolve(), fingerprints)
        contract, raw_hints, transport = _inputs(args, parent, rows, fingerprints)
        inputs = {"registry_run": parent["run_sha256"], "registry": parent["registry_sha256"],
                  "hints": contract["hints_sha256"]}
        if args.replay:
            inputs["replay_run"] = fingerprints.add(args.replay / "run.json")
            inputs["responses"] = fingerprints.add(args.replay / "responses.json")
        journal.record.update(parent=parent, input_sha256=inputs)
        (journal.out / "hints.json").write_bytes(raw_hints)
        hints = _json(raw_hints)
        evidence = _hints(hints, rows)
        journal.contract(contract)
        queries = _plan(rows, hints, contract["settings"])
        client = Client(transport, contract["settings"], journal.out)
        candidates = _discover(client, queries, evidence, contract["as_of"])
        buildings, summary = _account(rows, queries, candidates)
        if isinstance(transport, Replay) and transport.pending:
            raise ValueError("Unused requests in frozen snapshot")
        fingerprints.add(journal.out / "hints.json", inputs["hints"])
        for entry in client.manifest:
            if entry["path"]:
                fingerprints.add(journal.out / entry["path"], entry["sha256"])
        fingerprints.verify()
        outputs = (queries, client.manifest, candidates, buildings, summary)
        for name, value in zip(OUTPUTS, outputs):
            path = journal.out / name
            write_json(path, value)
            checksum = sha256(path)
            if args.replay and checksum != sha256(args.replay.expanduser() / name):
                raise ValueError(f"Replay differs from frozen {name}")
            journal.event("artifact_saved", path=name, sha256=checksum)
        complete_run(journal, "completed", summary=summary)
        return summary
    except BaseException as exc:
        complete_run(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registry-run", required=True, type=Path)
    parser.add_argument("--as-of", required=True, help="ISO timestamp including time zone")
    parser.add_argument("--out", required=True, type=Path, help="New private output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", action="store_true", help="Use generated replies")
    mode.add_argument("--replay", type=Path, help="Verify and replay a local snapshot")
    mode.add_argument("--capture", action="store_true", help="Allow live Commons metadata GETs")
    parser.add_argument("--user-agent", help="Product/version and contact for --capture only")
    parser.add_argument("--hints", type=Path, help="Private JSON keyed by registry_id")
    for name, (default, low, high) in LIMITS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            help=f"{low}..{high}, default {default}")
    args = parser.parse_args(argv)
    if args.user_agent is not None and not args.capture:
        parser.error("--user-agent is only used with --capture")
    out = args.out.expanduser().resolve()
    for source in (args.registry_run, args.replay):
        if source and out.is_relative_to(source.expanduser().resolve()):
            parser.error("Keep --out separate from input runs")
    if out.exists():
        parser.error("Choose a fresh --out directory")
    try:
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"GEO-002: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
