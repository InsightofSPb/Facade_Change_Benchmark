"""GEO-002/005. Discover Commons metadata or verify one reviewed file revision."""
from __future__ import annotations

import argparse
import calendar
import hashlib
import http.client
import importlib
import json
import os
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlencode, urlsplit

from PIL import Image

from .agentic.runner import complete_run
from .history_features import Fingerprints, _inside, digest
from .io import load_rgb, sha256, strict_json_decoder, write_json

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


def _check_agent(user_agent, flag):
    if (not user_agent or not user_agent.isascii() or not user_agent.isprintable()
            or not re.search(r"\S+/\S+ .*(?:https?://\S+|\S+@\S+)", user_agent)):
        raise ValueError(f"{flag} needs an identifying User-Agent with version and contact")
    if flag == "--fetch-media" and not re.match(
            r"[\w.-]+/[\w.-]+ .*(?:https?://[\w.-]+\.\w+|[\w.+-]+@[\w.-]+\.\w+)", user_agent):
        raise ValueError("Media User-Agent needs a product/version and URL or email")


class Capture:
    """Serial GETs to a single host. No redirects, authentication or media access."""

    def __init__(self, user_agent):
        _check_agent(user_agent, "--capture")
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
        self.raw = out / "raw" if out else None
        if self.raw:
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
                if self.raw:
                    with (self.raw / (key + ".body")).open("xb") as stream:
                        stream.write(reply.body)
                entry.update(path="raw/" + key + ".body",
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


def _conflicting_metadata(infos):
    # Timestamp and SHA-1 are already normalized in the revision identity.
    return len({digest({k: v for k, v in info.items() if k not in ("timestamp", "sha1")})
                for info in infos}) > 1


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
    if _conflicting_metadata(info for _, info, _ in versions):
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


def _candidate_id(number, info):
    return f"commons/{number}/" + digest(_revision(number, info))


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
                    candidate_id = _candidate_id(number, info)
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


MEDIA_KIND = "commons_reviewed_original"
MEDIA_OUTPUTS = ("media.json", "provenance.json", "rights.json", "summary.json")
MEDIA_POLICY = {"host": "upload.wikimedia.org", "timeout_seconds": 15,
                "max_bytes": 32 * 1024 * 1024, "max_pixels": 40_000_000,
                "redirects": 0, "formats": {"JPEG": "image/jpeg", "PNG": "image/png"}}
VIEW = ("registry_id", "side", "segment", "wall_candidate_id")


class _FrozenClient(Client):
    """Replay all metadata, indexing only the evidence received through the cutoff."""

    def __init__(self, replay, contract):
        super().__init__(replay, contract["settings"], None)
        self.limit = _instant(contract["as_of"])
        self.info = defaultdict(list)
        self.owners = defaultdict(set)

    def fetch(self, query):
        hits = super().fetch(query)
        for page, entry in hits:
            if _instant(_utc(entry["received_at"])) > self.limit:
                continue
            number = page["pageid"]
            if query["kind"] == "imageinfo":
                for info in page["imageinfo"]:
                    self.info[_candidate_id(number, info)].append(info)
            else:
                self.owners[number].update(query["registry_ids"])
        return hits

    def at_cutoff(self, candidate):
        """Discovery links belong to the page, metadata conflicts to one revision."""
        infos = self.info.get(candidate["candidate_id"], ())
        if candidate["metadata_known_by_cutoff"] and not infos:
            raise ValueError("Missing recorded imageinfo")
        return sorted(self.owners[candidate["page_id"]]), _conflicting_metadata(infos)


def _check_sequence(root, outputs, *, media=False, fetch=False):
    """Check the route-specific events in addition to RunStore IDs and hashes."""
    events = [_json(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
    expected = ["started", "preflight_verified"]
    if media:
        expected.append("review_checked")
    if fetch:
        expected.append("media_request")
    expected.extend(["artifact_saved"] * len(outputs))
    expected.append("completed")
    if ([e["event_type"] for e in events] != expected
            or media and (events[2]["decision"] != "approved" or events[2]["reasons"])
            or fetch and events[3]["host"] != MEDIA_POLICY["host"]):
        raise ValueError("Inconsistent Commons event sequence or authorization")


def _frozen_metadata(root, parent, rows, cutoff, fp, check_files):
    record, contract = _checked_run(root, KIND, OUTPUTS, fp)
    _check_sequence(root, OUTPUTS)
    replay = Replay(root, record)
    files = {*OUTPUTS, "request.json", "events.jsonl", "experiment_contract.json",
             "hints.json", ".run.lock"}
    files.update(r["path"] for r in replay.pending.values() if r["path"])
    check_files(root, record, files)
    config = record["config"]
    geo._fields(config, {"registry_run", "as_of", "example", "capture", "replay",
                         "hints", "user_agent", *LIMITS}, "Commons request")
    mode = contract["mode"]
    inputs = {"registry_run": parent["run_sha256"], "registry": parent["registry_sha256"],
              "hints": record["artifact_sha256"]["hints.json"]}
    options = {k: config[k] for k in LIMITS if config[k] is not None}
    if config["replay"] is not None:
        if (options or config["hints"] or not geo._text(config["replay"])
                or any(not re.fullmatch("[0-9a-f]{64}", record["input_sha256"][k])
                       for k in ("replay_run", "responses"))):
            raise ValueError("Invalid Commons replay configuration")
        inputs.update(replay_run=record["input_sha256"]["replay_run"],
                      responses=record["artifact_sha256"]["responses.json"])
        options = contract["settings"]
    elif config["user_agent"] != contract["user_agent"]:
        raise ValueError("Commons capture configuration mismatch")
    if mode == "capture":
        _check_agent(contract["user_agent"], "--capture")
    if (mode not in ("example", "capture")
            or (mode == "example" and not parent["synthetic"])
            or config["example"] is not (mode == "example" and config["replay"] is None)
            or config["capture"] is not (mode == "capture" and config["replay"] is None)
            or (not config["capture"] and config["user_agent"] is not None)
            or _utc(config["as_of"]) != cutoff or contract["as_of"] != cutoff
            or contract["settings"] != _settings(options) or record["input_sha256"] != inputs
            or contract["hints_sha256"] != inputs["hints"]
            or contract["parent"] != parent or record["parent"] != parent):
        raise ValueError("Commons registry, configuration or cutoff mismatch")
    start = _instant(_utc(contract["collected_at"]))
    for entry in replay.pending.values():
        if _instant(_utc(entry["received_at"])) < start:
            raise ValueError("Response predates Commons collection")
    hints = _json((root / "hints.json").read_bytes())
    client = _FrozenClient(replay, contract)
    queries = _plan(rows, hints, client.settings)
    candidates = _discover(client, queries, _hints(hints, rows), cutoff)
    outputs = (queries, client.manifest, candidates, *_account(rows, queries, candidates))
    if replay.pending:
        raise ValueError("Unused Commons responses")
    for name, data in zip(OUTPUTS, outputs):
        if digest(data) != digest(_json((root / name).read_bytes())):
            raise ValueError(f"Frozen Commons replay differs from {name}")
    return candidates, client, record["run_id"]


def _reviewed_candidate(item, source, candidates):
    geo._fields(item, {"schema", "purpose", "reviewer", "evidence", "analysis", "display",
                       "source_ref", "candidate_id", "page_id", "reported_sha1",
                       "version_timestamp", *VIEW}, "media review", {"other_views"})
    if (item["schema"] != "geo-005-review-v1" or item["purpose"] != "geo-004"
            or not all(geo._text(item[k]) for k in ("reviewer", "evidence"))
            or any(item[k] not in ("approved", "denied", "unknown")
                   for k in ("analysis", "display"))
            or not isinstance(item.get("other_views", []), list)):
        raise ValueError("Invalid media review purpose, evidence or rights")
    if item["source_ref"] != source:
        raise ValueError("Media review source_ref mismatch")
    candidate = next((c for c in candidates if c["candidate_id"] == item["candidate_id"]), None)
    if (candidate is None or not _page_id(item["page_id"]) or not _valid_sha1(item["reported_sha1"])
            or candidate["page_id"] != item["page_id"]
            or candidate["reported_sha1"] != item["reported_sha1"]
            or _utc(candidate["version_timestamp"]) != _utc(item["version_timestamp"])):
        raise ValueError("Reviewed Commons revision mismatch")
    return candidate


def _view(item, candidate, registry, review):
    key, side, segment = item["registry_id"], item["side"], item["segment"]
    if key is not None and (key not in registry or key not in candidate["reasons"]):
        raise ValueError("Substituted registry ID")
    if item["wall_candidate_id"] is not None and not geo._text(item["wall_candidate_id"]):
        raise ValueError("Invalid wall hypothesis")
    if key is not None:
        review._segment(registry[key], segment, side)
    elif side != "unknown" or segment is not None or item["wall_candidate_id"] is not None:
        raise ValueError("Unresolved ownership needs an unknown view")
    return {k: item[k] for k in VIEW}


def _timing(candidate, limit, review):
    frame = {"captured_at": review._date(candidate["capture_date"]),
             "published_at": review._date(candidate["publication_date"]),
             "available_at": candidate["availability"]["first_known_available_at"]}
    reasons = set(review._time_reasons(frame, limit))
    # A private original can be checked even when no capture date is established.
    reasons.discard("unknown_capture")
    if not candidate["metadata_known_by_cutoff"]:
        reasons.add("metadata_after_cutoff")
    if not candidate["availability"]["eligible_by_cutoff"]:
        reasons.add(candidate["availability"]["reason"])
    version = _instant(_utc(candidate["version_timestamp"]))
    if version > limit:
        reasons.add("revision_after_cutoff")
    if frame["captured_at"] and review._bounds(frame["captured_at"])[0] > version:
        reasons.add("capture_after_revision")
    if candidate["publication_date"]["raw"] is not None and not frame["published_at"]:
        reasons.add("uncertain_publication")
    return reasons


def _decision(item, candidate, candidates, client, registry, review):
    view = _view(item, candidate, registry, review)
    reasons = _timing(candidate, client.limit, review)
    excluded = any(r.endswith("_after_cutoff") for r in reasons)
    if item["analysis"] != "approved":
        reasons.add("analysis_" + item["analysis"])
    if view["registry_id"] is None:
        reasons.add("unresolved_building")
    copies = {}
    for c in candidates:
        if not _valid_sha1(c["reported_sha1"]) or (
                c["reported_sha1"].lower() != candidate["reported_sha1"].lower()):
            continue
        key = c["candidate_id"]
        owners, conflict = client.at_cutoff(c)
        current = c["metadata_known_by_cutoff"] and c["availability"]["eligible_by_cutoff"]
        if current:
            current = not any(r.endswith("_after_cutoff") for r in _timing(c, client.limit, review))
        copies[key] = {"page_id": c["page_id"], "version_timestamp": c["version_timestamp"],
                       "capture_date": c["capture_date"],
                       "metadata_requests": c["metadata_requests"],
                       "owners_by_cutoff": owners, "current": current}
        if not current:
            continue
        if c is candidate and view["registry_id"] is not None and view["registry_id"] not in owners:
            raise ValueError("Substituted registry ID at the Commons cutoff")
        if view["registry_id"] is not None and owners != [view["registry_id"]]:
            reasons.add("ambiguous_building" if c is candidate else "conflicting_copy_building")
        if review._date(c["capture_date"]) != review._date(candidate["capture_date"]):
            reasons.add("conflicting_copy_date")
        if conflict:
            reasons.add("conflicting_metadata")
    by_id = {c["candidate_id"]: c for c in candidates}
    for other in item.get("other_views", []):
        geo._fields(other, {"candidate_id", "evidence", *VIEW}, "other view")
        key = other["candidate_id"]
        if key not in copies or not geo._text(other["evidence"]):
            raise ValueError("Unrelated copy or missing evidence")
        other_view = _view(other, by_id[key], registry, review)
        if copies[key]["current"] and other_view != view:
            reasons.add("conflicting_copy_view")
    decision = ("excluded" if excluded or item["analysis"] == "denied" else
                "pending" if reasons else "approved")
    display = "not_released" if decision != "approved" else item["display"]
    rights = {"review": item, "decision": decision, "reasons": sorted(reasons),
              "display_decision": display, "public_display": display == "approved"}
    return rights, copies


def _original_url(info):
    url = info["url"]
    if (not geo._text(url) or not url.isascii() or not url.isprintable()
            or any(c in url for c in " ?#\\") or url == info.get("thumburl")):
        raise ValueError("Invalid original URL")
    location = urlsplit(url)
    path = unquote(location.path, errors="strict")
    original = r"/wikipedia/commons/(?:archive/)?([0-9a-f])/\1[0-9a-f]/[^/]+"
    if (location.scheme != "https" or location.netloc != MEDIA_POLICY["host"]
            or not path.isprintable() or "\\" in path or "%" in path
            or path.count("/") != location.path.count("/")
            or not re.fullmatch(original, path)
            or Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png")):
        raise ValueError("Expected a Wikimedia HTTPS original URL")
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    if (info.get("mime", mime) != mime
            or any(k in info and (type(info[k]) is not int or info[k] < 1)
                   for k in ("width", "height", "size"))
            or info.get("size", 0) > MEDIA_POLICY["max_bytes"]
            or info.get("width", 1) * info.get("height", 1) > MEDIA_POLICY["max_pixels"]):
        raise ValueError("Invalid imageinfo type, size or pixels")
    return location


def _fetch_original(location, agent, journal):
    """Exactly one direct GET. Never follow Location, retry or request a thumbnail."""
    timeout, maximum = MEDIA_POLICY["timeout_seconds"], MEDIA_POLICY["max_bytes"]
    conn = http.client.HTTPSConnection(location.hostname, timeout=timeout)
    deadline = time.monotonic() + timeout
    try:
        journal.record["actual_http_requests"] += 1
        journal.event("media_request", host=location.hostname)
        conn.request("GET", location.path, headers={"User-Agent": agent,
                                                   "Accept": "image/jpeg, image/png"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Media HTTP {response.status}, redirects are forbidden")
        mime = response.getheader("Content-Type", "").split(";")[0].strip().lower()
        if (mime not in MEDIA_POLICY["formats"].values()
                or response.getheader("Content-Encoding", "identity") != "identity"):
            raise ValueError("Unsupported HTTP media type or encoding")
        length = response.getheader("Content-Length")
        if length is not None and (not length.isdecimal() or int(length) > maximum):
            raise ValueError("Invalid or excessive media length")
        data = bytearray()
        while len(data) <= maximum:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Media deadline exceeded")
            if conn.sock:
                conn.sock.settimeout(remaining)
            block = response.read1(min(65536, maximum + 1 - len(data)))
            if not block:
                break
            data.extend(block)
            journal.record["http_bytes"] = len(data)
        if len(data) > maximum or (length is not None and len(data) != int(length)):
            raise ValueError("Excessive or incomplete media body")
        return data, mime
    finally:
        conn.close()


def _local_original(path, fp):
    if not path.is_file() or path.stat().st_size > MEDIA_POLICY["max_bytes"]:
        raise ValueError("Missing or excessive local original")
    with path.open("rb") as stream:
        data = stream.read(MEDIA_POLICY["max_bytes"] + 1)
    if len(data) > MEDIA_POLICY["max_bytes"]:
        raise ValueError("Excessive local original")
    fp.add(path, hashlib.sha256(data).hexdigest())
    return data


def _verify_original(folder, data, info, location, mime):
    if hashlib.sha1(data).hexdigest() != info["sha1"].lower():
        raise ValueError("Original SHA-1 differs from reviewed revision")
    checksum = hashlib.sha256(data).hexdigest()
    path = folder / checksum
    with path.open("xb") as stream:
        stream.write(data)
    try:
        with Image.open(path, formats=tuple(MEDIA_POLICY["formats"])) as image:
            width, height = image.size
            if width * height > MEDIA_POLICY["max_pixels"] or getattr(image, "is_animated", False):
                raise ValueError("Excessive pixels or animated original")
            actual = MEDIA_POLICY["formats"][image.format]
            suffix = ".png" if image.format == "PNG" else ".jpg"
            expected = {"width": width, "height": height, "size": len(data), "mime": actual}
            if (mime not in (None, actual)
                    or (unquote(location.path).lower().endswith(".png") != (suffix == ".png"))
                    or any(k in info and (type(info[k]) is not type(v) or info[k] != v)
                           for k, v in expected.items())):
                raise ValueError("Original type, size or dimensions disagree with imageinfo")
            image.verify()
        load_rgb(path)  # Native uint8 RGB/RGBA, no rotation, resampling or re-encoding.
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode original") from exc
    target = path.with_suffix(suffix)
    path.rename(target)
    if sha256(target) != checksum:
        raise ValueError("Stored original changed")
    return {"path": target.name, "sha256": checksum, "bytes": len(data), "mime": actual,
            "width": width, "height": height, "native_pixels": width * height}


def _previous(root, contract, fp, review):
    """Never dereference a path from a replay manifest outside its verified media root."""
    if (root / "media").is_symlink():
        raise ValueError("Symlink in media snapshot")
    manifest = _json(review._file(root, "media.json").read_bytes())
    row, = manifest["observations"]
    if (row["source_ref"] != contract["input_sha256"]["commons"]
            or row["image_id"] != "commons:" + contract["candidate_id"]):
        raise ValueError("Media replay differs from reviewed source_ref or revision")
    if not re.fullmatch(r"[0-9a-f]{64}\.(?:png|jpg)", row["path"]):
        raise ValueError("Invalid replay path")
    path = review._file(root / "media", row["path"])
    if path.stat().st_size > MEDIA_POLICY["max_bytes"]:
        raise ValueError("Excessive media snapshot")
    outputs = (*MEDIA_OUTPUTS, "media/" + row["path"])
    record, previous = _checked_run(root, MEDIA_KIND, outputs, fp)
    review.mp._check_files(root, record, {*outputs, ".run.lock", "events.jsonl", "request.json",
                                         "experiment_contract.json"})
    config = record["config"]
    modes = set(config) & {"fetch_media", "media_replay", "media_file"}
    fetch = "fetch_media" in modes
    _check_sequence(root, outputs, media=True, fetch=fetch)
    if fetch:
        _check_agent(config["user_agent"], "--fetch-media")
    elif config["user_agent"] is not None:
        raise ValueError("Unexpected offline User-Agent")
    if (len(modes) != 1 or not all(config[k] for k in modes)
            or config["example"] or config["capture"] or config["replay"] or config["hints"]
            or any(config[k] is not None for k in LIMITS)
            or _utc(config["as_of"]) != contract["as_of"]
            or previous != contract or record["parent"] != contract["parent"]
            or record["input_sha256"] != contract["input_sha256"]
            or record["actual_http_requests"] != int(fetch)
            or record["summary"]["actual_http_requests"] != record["actual_http_requests"]
            or record["http_bytes"] != (path.stat().st_size if fetch else 0)
            or record["original_sha256"] != row["sha256"]
            or record["artifact_sha256"][outputs[-1]] != row["sha256"]):
        raise ValueError("Different media review, source, original or configuration")
    return record, path


def _media_summary(review, observed, cutoff, folder, registry, hashes, rights, fp, requests):
    """Pass the staged exchange to the actual GEO-004 reader and pair selector."""
    settings = argparse.Namespace(media_manifest=folder / "media.json",
                                  media_root=folder / "media", as_of=cutoff)
    review._attach_media(settings, registry, observed, dict(hashes), fp)
    pairs = review._exchange(observed, hashes["registry"], cutoff)["pairs"]
    image_id = "commons:" + rights["review"]["candidate_id"]
    chosen, = [obs for obs in observed if obs["group_id"] == image_id]
    frame, = chosen["frames"]
    count = int(frame.get("rights") == "approved")
    return {"candidate_versions": len(observed), "not_reviewed": len(observed) - 1,
            "registry_buildings": len(registry),
            "reviewed_revisions": 1, "decision": rights["decision"], "reasons": rights["reasons"],
            "checked_revisions": count, "unique_photos": count, "buildings": count,
            "distinct_dates": int(count and frame["captured_at"] is not None),
            "sides": {s: int(count and chosen["side"] == s)
                      for s in ("street", "courtyard", "unknown")},
            "public_display_approvals": int(rights["public_display"]),
            "display_decision": rights["display_decision"],
            "pairs": len(pairs), "pair_reasons": sorted(set(chosen["reasons"] + frame["reasons"])),
            "verified_photo_coverage": None, "verified_wall_coverage": None,
            "actual_http_requests": requests}


def _media_run(args, journal):
    # Import lazily: GEO-004 already imports the Commons discovery module.
    review = importlib.import_module(".2026-12-21_geo_review", __package__)
    fp = Fingerprints()
    args.as_of = _utc(args.as_of, "--as-of")
    parent, rows = review._registry(args.registry_run, fp)
    registry = {row["registry_id"]: row for row in rows}
    candidates, client, source_id = _frozen_metadata(
        args.media_from, parent, rows, args.as_of, fp, review.mp._check_files)
    if journal.out.name in (source_id, parent["run_id"]):
        raise ValueError("Choose a distinct media run ID")
    inputs = {"registry_run": parent["run_sha256"], "registry": parent["registry_sha256"],
              "snapshot": fp.add(args.registry_run / "inputs/snapshot.json"),
              "commons": fp.add(args.media_from / "run.json"), "review": fp.add(args.media_review)}
    item = _json(args.media_review.read_bytes())
    candidate = _reviewed_candidate(item, inputs["commons"], candidates)
    rights, copies = _decision(item, candidate, candidates, client, registry, review)
    contract = {"parent": parent, "as_of": args.as_of, "input_sha256": inputs,
                "candidate_id": candidate["candidate_id"], "policy": MEDIA_POLICY,
                "source_sha256": fp.add(Path(__file__)), "seed": None}
    if getattr(args, "fetch_media", False):
        _check_agent(args.user_agent, "--fetch-media")
    journal.record.update(parent=parent, input_sha256=inputs)
    journal.contract(contract)
    journal.event("review_checked", decision=rights["decision"], reasons=rights["reasons"])
    manifest = {"schema": "geo-004-media-v1", "approved": True,
                "registry_sha256": inputs["registry"], "snapshot_sha256": inputs["snapshot"],
                "as_of": args.as_of, "observations": []}
    previous = original = None
    with TemporaryDirectory(dir=journal.out) as staging:
        folder = Path(staging)
        media = folder / "media"
        media.mkdir(mode=0o700)
        if rights["decision"] == "approved":
            info = client.info[candidate["candidate_id"]][0]
            location = _original_url(info)
            fp.verify()
            mime = None
            if hasattr(args, "media_replay"):
                previous, path = _previous(args.media_replay, contract, fp, review)
                if journal.out.name == previous["run_id"]:
                    raise ValueError("Choose a distinct replay run ID")
                journal.record["replay_run_sha256"] = fp.add(args.media_replay / "run.json")
                data = _local_original(path, fp)
            elif hasattr(args, "media_file"):
                data = _local_original(args.media_file, fp)
            elif getattr(args, "fetch_media", False):
                data, mime = _fetch_original(location, args.user_agent, journal)
            else:
                raise ValueError("Missing explicit media source")
            original = _verify_original(media, data, info, location, mime)
            journal.record["original_sha256"] = original["sha256"]
            manifest["observations"].append({
                "image_id": "commons:" + candidate["candidate_id"], "source_ref": inputs["commons"],
                **{k: item[k] for k in VIEW}, "rights": "approved",
                "path": original["path"], "sha256": original["sha256"]})
        elif hasattr(args, "media_replay"):
            raise ValueError("Replay requires the same approved review")

        provenance = {"source_ref": inputs["commons"], "candidate": candidate,
                      "copies": copies, "original": original,
                      "not_reviewed": [c["candidate_id"] for c in candidates if c is not candidate]}
        write_json(folder / "media.json", manifest)
        observed = list(review._commons_observations(candidates, inputs["commons"], client))
        summary = _media_summary(review, observed, args.as_of, folder, registry, inputs, rights, fp,
                                 journal.record["actual_http_requests"])
        for name, value in (("provenance.json", provenance), ("rights.json", rights),
                            ("summary.json", summary)):
            write_json(folder / name, value)
        if previous:
            for name in ("media.json", "rights.json", "provenance.json"):
                if sha256(folder / name) != previous["artifact_sha256"][name]:
                    raise ValueError(f"Media replay differs from {name}")
            if {**previous["summary"], "actual_http_requests": 0} != summary:
                raise ValueError("Inconsistent media summary")
        fp.verify()
        # Publish the manifest only after verifying every staged artifact and input.
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            journal.event("artifact_saved", path=path.relative_to(folder).as_posix(),
                          sha256=sha256(path))
        for name in ("media", "provenance.json", "rights.json", "summary.json", "media.json"):
            (folder / name).rename(journal.out / name)
    return summary


def run(args):
    media = hasattr(args, "media_from")
    if media:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.expanduser().resolve())
    config = {key: str(v.expanduser().resolve()) if isinstance(v, Path) else v
              for key, v in vars(args).items() if key != "out"}
    started = time.monotonic()
    if media:
        mask = os.umask(0o077)
        try:
            journal = geo.RunStore(args.out, config)
        finally:
            os.umask(mask)
        journal.record.update(kind=MEDIA_KIND, actual_http_requests=0, http_bytes=0)
    else:
        journal = geo.RunStore(args.out, config)
        journal.record["kind"] = KIND
    try:
        write_json(journal.out / "run.json", journal.record)
        if media:
            summary = _media_run(args, journal)
            journal.record["elapsed_seconds"] = time.monotonic() - started
            complete_run(journal, "completed", summary=summary)
            return summary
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
        if media:
            journal.record["elapsed_seconds"] = time.monotonic() - started
            for name in ("media.json", "media"):
                path = journal.out / name
                if path.exists():
                    path.rename(journal.out / (".unpublished-" + name))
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
    # Suppress new options on the legacy routes to preserve their saved configurations.
    mode.add_argument("--media-from", type=Path, default=argparse.SUPPRESS,
                      help="Completed GEO-002 run for one reviewed revision")
    parser.add_argument("--media-review", type=Path, default=argparse.SUPPRESS,
                        help="Private geo-005-review-v1 JSON")
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--media-file", type=Path, default=argparse.SUPPRESS,
                        help="Verify an authorized local original offline")
    origin.add_argument("--media-replay", type=Path, default=argparse.SUPPRESS,
                        help="Recheck a completed GEO-005 snapshot offline")
    origin.add_argument("--fetch-media", action="store_true", default=argparse.SUPPRESS,
                        help="Permit one HTTPS GET of the reviewed original")
    parser.add_argument("--user-agent", help="Product/version and contact for capture or fetch")
    parser.add_argument("--hints", type=Path, help="Private JSON keyed by registry_id")
    for name, (default, low, high) in LIMITS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            help=f"{low}..{high}, default {default}")
    args = parser.parse_args(argv)
    media = hasattr(args, "media_from")
    if media:
        flags = Counter(token.partition("=")[0] for token in (
            sys.argv[1:] if argv is None else argv))
        if any(flags[k] > 1 for k in ("--media-from", "--media-review", "--media-file",
                                      "--media-replay", "--fetch-media")):
            parser.error("Supply a single review and media source")
    source = any(hasattr(args, k) for k in ("media_file", "media_replay", "fetch_media"))
    if media != hasattr(args, "media_review") or source != media:
        parser.error("Supply --media-from, --media-review and exactly one media source together")
    if media and (args.hints or any(getattr(args, k) is not None for k in LIMITS)):
        parser.error("Media mode uses the frozen discovery settings")
    if args.user_agent is not None and not (args.capture or hasattr(args, "fetch_media")):
        parser.error("--user-agent is only used with --capture or --fetch-media")
    out = args.out.expanduser().resolve()
    for source in (args.registry_run, args.replay, getattr(args, "media_from", None),
                   getattr(args, "media_replay", None)):
        if source and out.is_relative_to(source.expanduser().resolve()):
            parser.error("Keep --out separate from input runs")
    if out.exists() or args.out.expanduser().is_symlink():
        parser.error("Choose a fresh --out directory")
    if media and any((p / "run.json").is_file() for p in out.parents):
        parser.error("Keep media output outside existing runs")
    try:
        with redirect_stdout(sys.stderr):
            summary = run(args)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError,
            OSError, http.client.HTTPException) as exc:
        code = "GEO-005" if media else "GEO-002"
        parser.exit(1, f"{code}: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
