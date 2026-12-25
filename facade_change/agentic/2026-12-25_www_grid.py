"""G2. Frozen photo-level controls and an independently scored WWW evidence ladder."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json
from .config import load_config

stages = importlib.import_module(".2026-12-18_www_interventions", __package__)
costs = importlib.import_module(".2026-11-16_www_costs", __package__)
plan, runner, diag = stages.plan, stages.runner, stages.diag
archive, actions, require = runner.archive, runner.actions, plan.require
VERSION = "2026-12-25-g2-v2"
PLAN, EXECUTION, REPORT = "www_grid_plan", "www_grid_execution", "www_grid_report"
ROUTES = (actions.F, "global", "direct_local", "hierarchical")
SNAPSHOTS = ("intact", "local_removal", "full_removal")
ORACLE = "oracle"
YES, NO, UNKNOWN, NA = diag.YES, diag.NO, diag.UNKNOWN, diag.NA


@contextmanager
def stage(out, kind, config, progress=None):
    """Use WWW's RunStore finalizer so repeated stage basenames keep distinct run IDs."""
    trial = f"{Path(out).name}-{uuid4().hex}"
    journal = runner.new_run(out, {**config, "trial_id": trial}, kind, progress)
    journal.record["run_id"] = trial
    summary = {}
    try:
        write_json(journal.out / "run.json", journal.record)
        journal.event("grid_trial_bound", trial_id=trial)
        yield journal, summary
        write_json(journal.out / "summary.json", summary)
        runner.finish_stage(journal, summary["status"], summary=summary)
    except BaseException as exc:
        runner.finish_stage(journal, "failed", error=str(exc))
        raise
    finally:
        journal.close()


def code():
    here = Path(__file__)
    names = (here, here.with_name("2026-12-25_www_grid_fixture.py"), Path(plan.__file__),
             Path(stages.__file__), Path(diag.__file__), Path(diag.evaluation.__file__),
             Path(costs.__file__), here.with_name("2026-11-15_www.py"),
             here.with_name("2026-11-15_www_demo.py"), here.with_name("runner.py"),
             here.parents[1] / "2026-10-14_temporal_experiment.py",
             here.parents[1] / "history_features.py")
    return {**runner.implementation_hashes(), **actions.source_hashes(examples=True),
            **{p.name: sha256(p) for p in names}}


def links(search):
    return {(e["evidence_id"], e["asset_index"]): e["rgb_sha256"]
            for e in search.index["entries"] if e["modality"] == "image"}


def source(search, photo, link, region=None):
    """Only index into the winning permitted record, never the first alias or display image."""
    key, number = link
    row = search.records[key]
    asset = row["assets"][number]
    return {"evidence_id": key, "asset_index": number, "asset": asset,
            "record_sha256": digest(row), "parent_evidence_id": row["parent_evidence_id"],
            "source_page_url": row["source_page_url"], "media_url": row["media_url"],
            "observation_date": row["observation_date"], "view_id": row["view_id"],
            "rights": row["rights"],
            "rgb_sha256": photo, "cell": region["cell"] if region else None,
            "bbox_xyxy": region["bbox_xyxy"] if region else [0, 0, asset["width"], asset["height"]],
            "image_sha256": region["crop_sha256"] if region else asset["sha256"]}


def target_photo(search, target):
    """Check the indexed attachment and its original file independently of any RGB tie."""
    key, n = target["evidence_id"], target["asset_index"]
    photos = links(search)
    require(type(n) is int and (key, n) in photos
            and search.records[key]["assets"][n]["sha256"] == target["sha256"],
            "wrong_target_owner")
    return photos[key, n]


def oracle_source(search, target, rejected):
    # G1 decides admission per record before collapsing equivalent links for ranking.
    key = target["evidence_id"]
    require(all(row["evidence_id"] != key for row in rejected), "missing_permitted_oracle_photo")
    photo = target_photo(search, target)
    region = next((r for r in search.index["regions"] if r["rgb_sha256"] == photo
                   and r["bbox_xyxy"] == target["bbox_xyxy"]), None)
    require(region is not None, "unreviewed_oracle_cell")
    hit = source(search, photo, (key, target["asset_index"]), region)
    material(search, hit)
    return hit


def order(hit):
    return -hit["score"], hit["evidence_id"], hit["asset_index"], hit["cell"] or []


def rank(search, parents, vectors, route, k, m):
    """One trace per evaluated vector. No evaluation of cells before shortlisting."""
    whole, shortlist, cells = [], [], []
    allowed = set(parents)

    def score(entry):
        return max(float(np.dot(q, entry["vector"])) for q in vectors)

    start = time.monotonic()
    if route in ("global", "hierarchical"):
        for entry in search.index["entries"]:
            photo = entry.get("rgb_sha256")
            if photo in parents and parents[photo] == (entry["evidence_id"], entry["asset_index"]):
                whole.append({**source(search, photo, parents[photo]), "score": score(entry)})
        whole.sort(key=order)
        if route == "hierarchical":
            shortlist = [h["rgb_sha256"] for h in whole[:m]]
            allowed = set(shortlist)
    split = time.monotonic()
    ranked = whole
    if route in ("hierarchical", "direct_local"):
        best = {}
        for region in search.index["regions"]:
            photo = region["rgb_sha256"]
            if photo not in allowed:
                continue
            hit = {**source(search, photo, parents[photo], region), "score": score(region)}
            cells.append(hit)
            if photo not in best or order(hit) < order(best[photo]):
                best[photo] = hit
        ranked = sorted(best.values(), key=order)
    ranking = [{**h, "rank": n} for n, h in enumerate(ranked, 1)]
    return {"whole": whole, "shortlist": shortlist, "shortlist_size": len(shortlist), "cells": cells,
            "whole_scored": len(whole), "cells_scored": len(cells),
            "whole_seconds": split - start, "cell_seconds": time.monotonic() - split,
            "ranking": ranking, "matches": ranking[:k]}


def material(search, hit):
    """Resolve and independently compare native pixels for a selected parent or exact cell."""
    key, number = hit["evidence_id"], hit["asset_index"]
    asset = search.records[key]["assets"][number]
    path = archive._inside(search.root, asset["path"])
    image, info = archive._image(path, asset["width"] * asset["height"], allow_grayscale=True)
    pixels = np.asarray(image)
    require(asset == hit["asset"] and info["sha256"] == asset["sha256"]
            and archive._rgb_hash(pixels) == hit["rgb_sha256"], "wrong_parent")
    if hit["cell"] is not None:
        x, y, right, bottom = hit["bbox_xyxy"]
        crop = pixels[y:bottom, x:right]
        path = search.crop_root / (archive._rgb_hash(crop) + ".png")
        stored, _ = archive._image(path, crop.shape[0] * crop.shape[1])
        require(np.array_equal(np.asarray(stored), crop), "different_native_slice")
    require(sha256(path) == hit["image_sha256"], "changed_display_bytes")
    return str(path)


def display(search, hits):
    """One ordinary source image OR native crop per slot. Never serialize ranking labels."""
    evidence, blocks = {}, []
    for hit in hits:
        name, number = hit["evidence_id"], hit["asset_index"]
        row = search.records[name]
        key = name if name not in evidence else f"{name}-asset-{number}"
        require(key not in evidence and (key == name or key not in search.records),
                "ambiguous_display_id")
        # Use the runner's public metadata allowlist, with exactly the selected attachment.
        view = SimpleNamespace(records={key: {**row, "evidence_id": key, "assets": [hit["asset"]]}},
                               root=search.root, index=search.index)
        record, content = runner._expose_archive(view, {"evidence_id": key}, 1)
        path = material(search, hit)
        x, y, right, bottom = hit["bbox_xyxy"]
        shape = [bottom - y, right - x]
        record.update(image_path=path, image_sha256=hit["image_sha256"], shape=shape,
                      record_sha256=hit["record_sha256"], source_id=name, asset_index=number)
        meta = json.loads(content[0]["text"])
        for field in ("source_page_url", "media_url", "rights", "source_warnings"):
            meta.pop(field)
        meta.update(shape=shape, source_id=name, page_index=hit["asset"].get("page_index"),
                    bbox_xyxy=hit["bbox_xyxy"])
        content[0]["text"] = json.dumps(meta, ensure_ascii=False)
        content[1]["path"] = path
        evidence[key] = record
        blocks.extend(content)
    return evidence, blocks


class Visual:
    """The runner owns generation, deadlines, charging, retries and final validation."""

    def __init__(self, search, q, public, route, supplied=None):
        self.search, self.route, self.public = search, route, public
        self.question, self.query, self.supplied = q, public["query"], supplied
        self.trace = {"selected": [], "attempted": False}

    def admit(self):
        start = time.monotonic()
        self.search._verify_inputs()
        self.parents, excluded = self.search._local_links(self.question, self.public["exclude"])
        self.searching = bool(self.parents) and self.route != ORACLE
        self.trace.update(eligible=len(self.parents), excluded=excluded, attempted=self.searching,
                          eligibility_seconds=time.monotonic() - start)

    def present(self, pool, deadline):
        tool = None
        if self.route == ORACLE:
            hit = self.supplied
            require(hit is not None, "missing_oracle_source")
            link = hit["evidence_id"], hit["asset_index"]
            denied = {row["evidence_id"] for row in self.trace["excluded"]}
            require(link[0] not in denied and links(self.search).get(link) == hit["rgb_sha256"],
                    "oracle_not_permitted")
            hits = [hit]
        elif not self.searching:
            hits = []
        else:
            vectors, _ = self.search._query(self.query, None, pool, deadline=deadline)
            result = rank(self.search, self.parents, vectors, self.route,
                          self.public["k"], self.public["m"])
            self.trace.update(result)
            hits = result["matches"]
            tool = {"arguments": {"query": self.query, "limit": self.public["k"]},
                    "result": {**result, "status": "ok" if hits else "no_matches"}}
        selected = hits[:self.public["slots"]]
        records, blocks = display(self.search, selected)
        self.trace["selected"] = [{**hit, "display_id": key} for hit, key in zip(selected, records)]
        return records, blocks, tool


def filtered(corpus, photos, family, clues):
    """Project at asset granularity. Preserve unrelated pages and independent sources."""
    retained = []
    for row in corpus["records"]:
        key = row["evidence_id"]
        assets = [a for n, a in enumerate(row["assets"]) if photos.get((key, n)) not in family]
        if row["assets"] and not assets:
            continue
        kept = {**row, "assets": assets}
        for field in ("title", "source_text", "publisher", "creator"):
            if kept[field] and plan.contains_clue(kept[field], clues):
                kept[field] = None
        require(not plan.contains_clue(kept, clues), "target_alias_in_retained_source")
        retained.append(kept)
    return {**corpus, "records": retained}


def open_grid(link, config, identities, fp, synthetic):
    path = Path(link["path"])
    require(path.is_absolute() and link["sha256"] and path.name == "index.json", "expected_grid_index")
    fp.add(path, link["sha256"])
    search = archive.ArchiveSearch(path, config, fp, synthetic=synthetic, identities=identities)
    require(search.index["schema_version"] == 2, "explicit_g1_v2_required")
    search.crop_root = Path(read_json(path.with_name("config.json"))["crop_root"])
    return search


def inspect_family(case, search, full, q, fp):
    """Review is exhaustive over actual bytes. IDs alone cannot confer equivalence."""
    target = case["target"]
    photo = target_photo(search, target)
    photos = links(search)
    require(case["physical_building_id"] == search.identities.physical(q["building_id"])
            and not search.identities.pending(q["building_id"]), "wrong_target_owner")
    useful = case["useful"]
    family = set(useful)
    regions = search.index["regions"]
    require(photo in family and family <= set(photos.values()), "unknown_equivalent")
    for rgb, boxes in useful.items():
        members = [r["bbox_xyxy"] for r in regions if r["rgb_sha256"] == rgb]
        require(isinstance(boxes, list) and all(b in members for b in boxes), "unknown_useful_cell")
    require(target["bbox_xyxy"] in useful[photo], "unreviewed_oracle_cell")
    removed = {key for key in search.records if key not in full.records}
    hashes = {search.records[key]["assets"][i]["sha256"]
              for (key, i), rgb in photos.items() if rgb in family}
    slices = {r[k] for r in regions if r["rgb_sha256"] in family
              for k in ("crop_rgb_sha256", "crop_sha256")}
    require(case["clues"] and all(plan.normalized(c) for c in case["clues"]), "missing_clue_review")
    blocked = [plan.normalized(v) for v in {*case["clues"], *hashes, *family, *removed}]
    expected = filtered(search.corpus, photos, family, blocked)
    require(full.corpus == expected and not family.intersection(links(full).values()),
            "incomplete_full_removal_or_lost_attachment")
    # Full snapshots must have independent storage. No dependency on an intact crop or response cache.
    index = Path(case["full_index"]["path"])
    config = read_json(index.with_name("config.json"))
    cache = Path(config["cache_root"]) if config["cache_root"] else None
    require(full.root != search.root and full.crop_root.parent == (cache or index.parent)
            and search.crop_root != full.crop_root, "shared_full_removal_cache")
    keys = ("image_grid", "grid_version", "jina_options", "text_chars")
    require(all(search.index[k] == full.index[k] for k in keys), "different_grid_settings")
    if full.index["entries"]:
        require(search.index["space"] == full.index["space"]
                and search._resources == full._resources, "different_grid_space")
    # Shared blank cells can be legitimate. Never retain a target-specific crop as another source.
    shared = {r[k] for r in regions if r["rgb_sha256"] not in family
              for k in ("crop_rgb_sha256", "crop_sha256")}
    blocked.extend(slices - shared)
    calls = read_json(index.with_name("calls.json"))
    require(not plan.contains_clue([full.index, full.corpus, calls], blocked), "full_index_leak")
    if cache:
        expected = {call["response"]["cache_key"]: call["response"] for call in calls}
        allowed_files = {full.crop_root.name, *(k + ".json" for k in expected)}
        require({p.name for p in cache.iterdir()} <= allowed_files, "unrelated_cached_responses")
        for key, response in expected.items():
            entry = runner.qa.read_bound(cache / (key + ".json"), fp)
            require(entry["key"] == key and entry["response_sha256"] == digest(entry["response"])
                    and all(entry["response"].get(k) == response.get(k)
                            for k in ("vectors", "space", "image_inputs", "provenance"))
                    and not plan.contains_clue(entry, blocked), "removed_family_in_cache")
    originals = {archive._inside(full.root, a["path"])
                 for row in full.records.values() for a in row["assets"]}
    crops = {full.crop_root / (r["crop_rgb_sha256"] + ".png") for r in full.index["regions"]}
    require({p.resolve() for p in (full.root / "assets").rglob("*") if p.is_file()} == originals
            and {p.resolve() for p in full.crop_root.rglob("*") if p.is_file()} == crops,
            "unaccounted_derived_assets")
    local = set(case["local_family"])
    require(local and local <= {o["observation_id"] for o in q["observations"]}, "missing_local_review")
    keep = []
    reviewed = set()
    for obs in q["observations"]:
        fp.add(obs["rgb_path"], obs["rgb_sha256"])
        image, _ = archive._image(obs["rgb_path"], np.prod(q["frame"]["shape"]).item())
        rgb = archive._rgb_hash(np.asarray(image))
        if obs["observation_id"] in local:
            reviewed.add(rgb)
            continue
        if rgb not in family | slices:
            keep.append((rgb, obs))
    keep = [obs for rgb, obs in keep if rgb not in reviewed]
    require(keep and len(keep) < len(q["observations"]), "missing_independent_local_context")
    retained = {o["date"] for o in keep}
    reduced = {**q, "observations": keep, "task_dates": [d for d in q["task_dates"] if d in retained]}
    hidden = [plan.normalized(v) for o in q["observations"] if o not in keep
              for v in (o["observation_id"], o["rgb_sha256"])]
    displaced_dates = {o["date"] for o in q["observations"]} - retained
    require(not any(date in q["question"] for date in displaced_dates), "removed_date_in_question")
    require(not plan.contains_clue([reduced, actions.example_set()], [*blocked, *hidden]),
            "local_or_demonstration_leak")
    return reduced, sorted(blocked), sorted(hidden)


def check_label(label, q, search, rejected):
    """Validate reviewed IDs and precision in this arm without deriving truth from missing material."""
    assessment = label["assessment"]
    if assessment == "insufficient_evidence":
        return
    local = {o["observation_id"]: runner.qa.earliest_interval({"present_by": o["date"]})
             for o in q["observations"]}
    if q["task"] == "earliest_evidence":
        require(assessment == "earliest_presence", "wrong_question_label")
        interval = runner.qa.earliest_interval(label)
        denied = {r["evidence_id"] for r in rejected}
        for key in [label["earliest_observation_id"], *label.get("equivalent_observation_ids", [])]:
            if key in local:
                expected = local[key]
            else:
                require(key in search.records and key not in denied, "answer_refers_to_removed_source")
                capture = search.records[key]["observation_date"]
                expected = {k: capture[k] for k in ("start", "end", "precision")}
            require(interval == expected, "different_earliest_interval")
    elif q["task"] == "archival_qa":
        require(assessment == "archival_fact" and label.get("acceptable_structured_answers"),
                "missing_accepted_answers")
        for answer in label["acceptable_structured_answers"]:
            require(answer["decision"] == "supported"
                    and set(answer["observation_ids"]) <= set(search.records) | set(local),
                    "answer_refers_to_removed_source")
    else:
        require(assessment in ("confirmed_change", "confirmed_stability"), "wrong_question_label")


def prepare(path, out, *, synthetic=False):
    """Freeze three public inputs per question and one private scoring key before dispatch."""
    fp = Fingerprints()
    link = plan.reference(path)
    spec = plan.bound(link, fp)
    approval = runner.qa.read_bound(Path(path).with_suffix(".approval.json"), fp)
    require(approval["status"] == "approved" and approval["spec_sha256"] == link["sha256"]
            and approval["reviewer"].strip(), "unapproved_grid_spec")
    require(set(spec) == {"version", "seed", "k", "m", "slots", "config", "questions", "identity",
                          "index", "cases"} and spec["version"] == VERSION, "invalid_g2_spec")
    k, m, slots = spec["k"], spec["m"], spec["slots"]
    require(all(type(v) is int and v > 0 for v in (k, m, slots))
            and slots <= k and k <= m, "invalid_grid_budget")
    plan.bound(spec["config"], fp)
    config = {**load_config(spec["config"]["path"]), "cache_root": None}
    require(config["models"]["qwen"].get("seed", 0) == spec["seed"], "different_generation_seed")
    protocol, budgets = runner.protocol_config(config, {"max_archive_records": k,
                                                        "max_archive_images": slots})
    identity = spec["identity"] or {}
    ids = archive.identity.Identities(identity.get("path"), fp, identity.get("sha256"),
                                      pending_candidates=True)
    public = plan.bound(spec["questions"], fp)
    runner.public_questions(Path(spec["questions"]["path"]))
    cases = diag.by_question(spec["cases"], "grid_cases")
    require(cases and cases.keys() == diag.by_question(public["questions"], "questions").keys(),
            "unpaired_grid_questions")
    search = open_grid(spec["index"], config, ids, fp, synthetic)
    roots = [Path(c["full_index"]["path"]).parent for c in cases.values()]
    stores = [Path(plan.bound(c["full_index"], fp)["corpus_path"]).parent for c in cases.values()]
    stages.separate(Path(out).resolve(), fp.files, search.root, search.crop_root,
                    Path(spec["index"]["path"]).parent, *roots, *stores)
    frozen = {"version": VERSION, "code": code(), "spec": link, "synthetic_fixture": synthetic}
    with stage(out, PLAN, frozen) as (journal, summary):
        cells = []
        for i, original in enumerate(public["questions"]):
            qid = original["question_id"]
            case = cases[qid]
            require(set(case) == {"question_id", "physical_building_id", "target", "local_family",
                                  "useful", "clues", "exclude", "full_index", "answers"}
                    and set(case["answers"]) == set(SNAPSHOTS), "incomplete_grid_case")
            require(isinstance(case["exclude"], list) and set(case["exclude"]) <= set(search.records),
                    "unknown_exclusion")
            require(original["split"].casefold() != "test", "final_test_out_of_scope")
            full = open_grid(case["full_index"], config, ids, fp, synthetic)
            reduced, blocked, hidden = inspect_family(case, search, full, original, fp)
            for name in SNAPSHOTS:
                q = original if name == "intact" else reduced
                active = full if name == "full_removal" else search
                local_ids = {o["observation_id"] for o in q["observations"]}
                require(not set(active.records).intersection(local_ids),
                        "local_archive_id_collision")
                folder = journal.out / f"{i:04d}-{name}"
                folder.mkdir()
                question_path = folder / "questions.json"
                write_json(question_path, {**public, "questions": [q]})
                runner.public_questions(question_path)
                contract = runner.execution_contract(
                    question_path, config, active.sha256, actions.F_MODES, protocol, budgets,
                    synthetic, ids.source)
                runner.freeze_policy(contract, [q], fp, active)
                require(runner.valid_conditions(contract), "incompatible_f_producer")
                prep = runner._prepare(q, None, fp, protocol)[0]
                require(not prep["omitted_observations"], "local_cap_drops_evidence")
                excluded = sorted(set(case["exclude"]).intersection(active.records))
                parents, rejected = active._local_links(q, excluded)
                permitted = set(parents).intersection(case["useful"])
                access = runner.policy.permission(q)
                query = runner.policy.archive_query(q, protocol["max_query_chars"], access)["query"]
                public_cell = {"contract": contract, "query": query, "permission": access,
                               "k": k, "m": m, "slots": slots, "crop_slots": slots, "exclude": excluded}
                supplied = None
                if name == "local_removal":
                    supplied = oracle_source(active, case["target"], rejected)
                check_label(case["answers"][name], q, active, rejected)
                cells.append({"question": plan.reference(question_path), "condition": name,
                              "index": case["full_index"] if name == "full_removal" else spec["index"],
                              "public": public_cell, "question_id": qid,
                              "physical": case["physical_building_id"],
                              "present": bool(set(links(active).values()).intersection(case["useful"])),
                              "eligible": bool(permitted), "excluded": rejected, "oracle": supplied,
                              "blocked": (blocked if name == "full_removal" else []),
                              "local_blocked": hidden if name != "intact" else []})
        fp.verify()
        manifest = {**frozen, "input_sha256": fp.files, "cases": cases, "cells": cells}
        write_json(journal.out / "plan.private.json", manifest)
        summary.update(status="completed", model_calls=0, worker_calls=0, questions=len(cases),
                       trajectories=13 * len(cases), k=k, m=m, slots=slots,
                       plan_sha256=sha256(journal.out / "plan.private.json"))
    return summary


def verified(link, kind, fp):
    path = Path(link["path"])
    require(path.name == "run.json", "expected_run_json")
    fp.add(path, link["sha256"])
    missing = []
    run = diag.run_record(path.parent, kind, fp, missing)
    inventory = {str(f.relative_to(path.parent)) for f in path.parent.rglob("*")
                 if f.is_file() and f != path}
    require(not missing and inventory == set(run["artifact_sha256"])
            and run["status"] in ("completed", "completed_with_errors"), "incomplete_grid_run")
    require(run["run_id"] == run["config"]["trial_id"] and run["config"]["version"] == VERSION
            and run["config"]["code"] == code(),
            "different_grid_producer")
    return run


def load_plan(link, fp):
    run = verified(link, PLAN, fp)
    root = Path(link["path"]).parent
    manifest = runner.qa.read_bound(root / "plan.private.json", fp, run["summary"]["plan_sha256"])
    require(manifest["synthetic_fixture"] and run["config"]["synthetic_fixture"],
            "only_procedural_execution_available")
    for path, expected in manifest["input_sha256"].items():
        fp.add(path, expected)
    spec = plan.bound(manifest["spec"], fp)
    require(manifest["spec"] == run["config"]["spec"] and manifest["code"] == code()
            and manifest["cases"] == diag.by_question(spec["cases"], "plan"),
            "incompatible_scoring_key")
    # Re-enumerate the removal directories as well as verifying the frozen file hashes.
    for cell in manifest["cells"]:
        if cell["condition"] == "intact":
            case = manifest["cases"][cell["question_id"]]
            q, search = inputs(cell, fp, case)
            full = open_grid(case["full_index"], cell["public"]["contract"]["config"],
                             search.identities, fp, True)
            inspect_family(case, search, full, q, fp)
    return manifest


def f_exclusions(search, q, public, rejected):
    """Use G1 photo admission before native F ranking. Documents keep F's passage rules."""
    denied = {r["evidence_id"]: r["reason"] for r in rejected}
    if not public["permission"]["archive"] or q.get("question_scope") == "supplied_observations":
        return denied
    for key, row in search.records.items():
        if row["record_type"] != "document" or key in public["exclude"]:
            continue
        try:
            actions.tools.openable(search, q, key, {key: (q["question_id"], digest(row))})
        except ValueError as exc:
            denied[key] = str(exc)
        else:
            denied.pop(key, None)
    return denied


def inputs(cell, fp, case):
    public = cell["public"]
    contract = public["contract"]
    require(runner.valid_conditions(contract) and contract["synthetic_fixture"], "different_f_policy")
    q, = plan.bound(cell["question"], fp)["questions"]
    identity = contract.get("identity_source", {})
    ids = archive.identity.Identities(identity.get("path"), fp, identity.get("sha256"),
                                      pending_candidates=True)
    search = open_grid(cell["index"], contract["config"], ids, fp, True)
    require(q["question_id"] == cell["question_id"]
            and cell["question"]["sha256"] == contract["questions_sha256"]
            and search.sha256 == contract["archive_index_sha256"], "changed_public_snapshot")
    require(public["exclude"] == sorted(set(case["exclude"]).intersection(search.records)),
            "changed_source_exclusions")
    _, rejected = search._local_links(q, public["exclude"])
    require(rejected == cell["excluded"], "different_admission")
    # Reconstruct the approved Oracle from the spec on both execution and offline readback.
    expected = (oracle_source(search, case["target"], rejected)
                if cell["condition"] == "local_removal" else None)
    require(cell["oracle"] == expected, "different_oracle_source")

    # Restrict only this G2 search instance, before F spends any candidate slots.
    denied = f_exclusions(search, q, public, rejected)
    native = search.search

    def scoped(*args, exposed=(), **kwargs):
        return native(*args, exposed=set(exposed).union(denied), **kwargs)

    search.search = scoped
    return q, search


def routes(cell):
    return (*ROUTES, ORACLE) if cell["condition"] == "local_removal" else ROUTES


def run_route(journal, base, cell, route, q, search, prepared, pool_factory):
    public = cell["public"]
    contract = public["contract"]
    config = contract["config"]
    scope = runner.policy.checked_choice(contract, runner.policy.D, q, prepared[0])
    visual = None
    if route != actions.F:
        visual = Visual(search, q, public, route, cell["oracle"] if route == ORACLE else None)
    mode = actions.F if route == actions.F else actions.MODE
    folder = base / route
    models = {r: config["models"][r] for r in ("qwen", "jina")}
    with pool_factory(models, base / (route + "-workers"), gpu_mode=config["gpu_mode"],
                      timeout=config["worker_timeout"], cache_dir=None) as pool:
        def dispatch(role, request):
            if cell["blocked"] and plan.contains_clue(request, cell["blocked"]):
                raise RuntimeError("removed_family_in_request")
            if role == "qwen" and cell["local_blocked"]:
                require(not plan.contains_clue(request["messages"][:2], cell["local_blocked"]),
                        "local_clue_in_request")
            response = pool.call(role, request)
            require(not response.get("cache_hit") and not response.get("usage", {}).get("cache_hits"),
                    "cross_snapshot_cache_replay")
            return response

        result = runner._condition(q, mode, *prepared, search, SimpleNamespace(call=dispatch), config,
                                   contract["protocol"], contract["budgets"], folder, digest(contract),
                                   journal, paired_e=True, adaptive_scope=scope, f_contract=contract,
                                   visual=visual)
    if visual:
        write_json(folder / "ranking.json", visual.trace)
    return result["status"]


def execute(link, out, pool_factory, progress=None):
    fp = Fingerprints()
    manifest = load_plan(link, fp)
    stages.separate(Path(out), manifest["input_sha256"], Path(link["path"]).parent)
    frozen = {"version": VERSION, "plan": link, "code": code(), "reuse": "disabled"}
    with stage(out, EXECUTION, frozen, progress) as (journal, summary):
        roster = []
        for i, cell in enumerate(manifest["cells"]):
            q, search = inputs(cell, fp, manifest["cases"][cell["question_id"]])
            folder = journal.out / f"{i:04d}"
            folder.mkdir()
            prepared = runner._prepare(q, folder, fp, cell["public"]["contract"]["protocol"])
            for route in routes(cell):
                journal.event("mode_started", case_id=q["question_id"], mode=route)
                status = run_route(journal, folder, cell, route, q, search, prepared, pool_factory)
                roster.append({"question_id": q["question_id"], "snapshot": cell["condition"],
                               "route": route, "status": status})
                journal.event("mode_completed", case_id=q["question_id"], mode=route, status=status)
        fp.verify()
        bad = sum(r["status"] == "error" for r in roster)
        write_json(journal.out / "roster.json", roster)
        summary.update(status="completed_with_errors" if bad else "completed",
                       errors=bad, rows=len(roster))
    return summary


def native_trace(search, q, public, exposure):
    """F retrieved a record. Only unambiguous permitted photos earn photo credit."""
    parents, rejected = search._local_links(q, public["exclude"])
    denied = f_exclusions(search, q, public, rejected)
    photos = links(search)
    rounds, matches, selected = [], [], []
    for tool in exposure["tools"]:
        result = tool.get("result", {})
        ranked = {r["evidence_id"] for r in result.get("base_ranking", [])}
        require(not ranked.intersection(denied), "restricted_f_candidate")
        observation = None
        if result:
            native = {**result, "ranking": result["base_ranking"]}
            filtered, observation = actions.tools.search_archive(
                search, q, native, tool["arguments"]["limit"])
            require(filtered == result, "different_f_ranking")
        scored = sum(e["evidence_id"] in ranked for e in search.index["entries"])
        rounds.append({"query": tool["arguments"]["query"], "ranking": result.get("ranking"),
                       "observation": observation,
                       "records_scored": len(ranked),
                       "entries_scored": scored,
                       "native": result.get("base_ranking"), "excluded": result.get("policy_excluded"),
                       "error": tool.get("error")})
        for item in result.get("matches", []):
            key = item["evidence_id"]
            possible = [source(search, rgb, link) for link, rgb in photos.items() if link[0] == key]
            identities = {p["rgb_sha256"] for p in possible}
            known = key not in denied and len(identities) == 1
            matches.append({**item, "rank": len(matches) + 1, "attachments": possible,
                            "permitted": key not in denied, "resolved": known,
                            "rgb_sha256": possible[0]["rgb_sha256"] if known else None})
    for key, row in exposure["evidence"].items():
        if row["origin"] != "archive":
            continue
        require(key not in denied, "restricted_f_source")
        if not row["image_path"]:
            continue
        record = search.records[key]
        asset = archive.image_assets(record)[0]
        link = (key, record["assets"].index(asset))
        selected.append({**source(search, photos[link], link), "display_id": key})
    return {"attempted": bool(rounds), "rounds": rounds, "eligible": len(parents),
            "excluded": rejected, "f_excluded": denied, "matches": matches, "selected": selected,
            "actions": exposure["adaptive_steps"]}


def check_candidate_blocks(messages, trace):
    """Check all public fields even on rejected attempts and missing final replies."""
    visible = []
    for message in messages:
        if message["role"] != "user":
            continue
        for block in message["content"]:
            text = block.get("text", "").lstrip()
            if text.startswith("{"):
                value = json.loads(text)
                if value.get("tool") == "search_archive":
                    visible.append(value)
    expected = [r["observation"] for r in trace["rounds"] if r["observation"]]
    require(visible == expected[:len(visible)], "different_public_f_candidates")


def verify_selected(search, trace):
    photos = links(search)
    regions = {(r["rgb_sha256"], tuple(r["cell"])): r for r in search.index["regions"]}
    for item in trace["selected"]:
        link = item["evidence_id"], item["asset_index"]
        rgb = photos[link]
        region = regions[rgb, tuple(item["cell"])] if item["cell"] is not None else None
        expected = source(search, rgb, link, region)
        require(all(item[k] == v for k, v in expected.items()), "wrong_selected_asset")
        material(search, item)


def deliveries(folder, result, exposure, search, trace, cell, fp, q, local):
    """An exposure entry records selection. A decoded input receipt confirms delivery."""
    verify_selected(search, trace)
    selected = {h["display_id"]: h for h in trace["selected"]}
    calls, final, charged = [], {}, 0
    measured = Counter()
    contract = cell["public"]["contract"]
    ledger = result["costs"]
    for entry in ledger["calls"]:
        path = folder / "calls" / Path(entry["artifact"]).name
        if entry.get("pending"):
            require(result["status"] == "error" and ledger["incomplete"], "unrecorded_dispatch")
            request, response = entry["request"], {"status": UNKNOWN}
        else:
            saved = runner.qa.read_bound(path, fp, entry["sha256"])
            request, response = saved["request"], saved["response"]
            require(saved["role"] == entry["role"] and not response.get("cache_hit"),
                    "incompatible_call")
            actions.charge(measured, request, response)
        stable = {k: v for k, v in request.items() if k != "timeout_seconds"}
        require(not plan.contains_clue(request, cell["blocked"]), "removed_clue_in_saved_request")
        receipt = {"role": entry["role"], "status": response["status"],
                   "call_sha256": entry.get("sha256"),
                   "request_sha256": digest(request), "semantic_request_sha256": digest(stable),
                   "delivery": [], "error": response.get("error")}
        calls.append(receipt)
        if entry["role"] != "qwen":
            continue
        final = {}
        messages = request["messages"]
        if result["condition"] == actions.F:
            check_candidate_blocks(messages, trace)
        require(request["geometry"] == {"question_id": q["question_id"], "frame": q["frame"],
                                        "www_contract_sha256": digest(contract)}
                and messages[1]["content"][1:] == runner._photo_blocks(local), "changed_public_request")
        if result["status"] != "error":
            actions.check_request(request, response)
        actions.check_prompt(result["condition"], messages)
        require(not plan.contains_clue(messages[:2], cell["local_blocked"]), "removed_local_in_prompt")
        blocks = [b for m in messages for b in m["content"] if b["type"] == "image"]
        images = response.get("image_inputs")
        if images is not None:
            require(len(blocks) == len(images), "different_image_receipt_count")
        for i, block in enumerate(blocks):
            key, path = block.get("evidence_id"), block["path"]
            hit = selected.get(key)
            if hit:
                require(material(search, hit) == path, "different_selected_path")
                charged += int(hit["cell"] is not None)
            elif key is None:
                charged += 1
            checksum = fp.add(path)
            if key:
                row = exposure["evidence"][key]
                require(row["image_path"] == path and row["image_sha256"] == checksum,
                        "changed_request_pixels")
            state = UNKNOWN
            if images is not None:
                require(images[i]["path"] == path and images[i]["sha256"] == checksum,
                        "wrong_worker_receipt")
                if response["status"] == "ok":
                    state = YES
            receipt["delivery"].append({"evidence_id": key, "sha256": checksum, "received": state})
            final[key] = state
    require(all(measured[k] == v for k, v in ledger.items() if k.startswith("budget_")),
            "different_dispatched_cost")
    if result["status"] != "error":
        actions.check_limits(measured, contract["budgets"], ledger["elapsed_seconds"])
    return calls, final, charged


def verify_visual(cell, route, q, search, folder, trace, result, exposure, fp):
    public = cell["public"]
    parents, excluded = search._local_links(q, public["exclude"])
    require(excluded == trace["excluded"] == cell["excluded"] and len(parents) == trace["eligible"],
            "different_admission")
    require(trace["attempted"] == (route != ORACLE and bool(parents)), "different_search_decision")
    if route == ORACLE:
        require(not trace["attempted"] and not exposure["tools"]
                and not any(e["role"] == "jina" for e in result["costs"]["calls"]), "oracle_searched")
        hits = [cell["oracle"]]
    elif trace.get("ranking") is not None:
        entry, = [e for e in result["costs"]["calls"] if e["role"] == "jina"]
        path = folder / "calls" / Path(entry["artifact"]).name
        saved = runner.qa.read_bound(path, fp, entry["sha256"])
        request = saved["request"]
        require(request["texts"] == [public["query"]] and request["task"] == "retrieval.query"
                and "image_paths" not in request, "different_visual_query")
        vector, space = archive.checked_embedding(saved["response"], search.synthetic)
        resources = saved["response"].get("provenance", {}).get("resources", [])
        require(space == search.index["space"] and len(vector) == search.index["dimensions"]
                and archive._resource_ids(resources) == search._resources, "query_space")
        replay = rank(search, parents, [vector], route, public["k"], public["m"])
        for key, value in replay.items():
            if not key.endswith("_seconds"):
                require(trace[key] == value, "different_scoring_trace_" + key)
        hits = replay["matches"][:public["slots"]]
    else:
        require(not parents or result["status"] == "error", "missing_visual_ranking")
        hits = []
    attempts = [c for c in result["costs"]["calls"] if c["role"] == "qwen"]
    if result["status"] != "error" or trace["selected"] or attempts:
        records, blocks = display(search, hits)
        shown = {k: v for k, v in exposure["evidence"].items() if v["origin"] == "archive"}
        require(trace["selected"] == [{**hit, "display_id": key} for hit, key in zip(hits, records)]
                and records == shown, "unexpected_presentation")
        for entry in attempts:
            path = folder / "calls" / Path(entry["artifact"]).name
            saved = (entry if entry.get("pending")
                     else runner.qa.read_bound(path, fp, entry["sha256"]))
            messages = saved["request"]["messages"]
            require(not blocks or messages[2] == {"role": "user", "content": blocks},
                    "changed_presentation")
            options = json.loads(messages[-1]["content"][0]["text"])
            require(set(options["action_contract"]) == {"final"}, "extra_visual_action")


def score(cell, case, route, trace, result, final, q, search):
    family = case["useful"]
    oracle = route == ORACLE
    matches = trace.get("matches", [])
    hits = [h for h in matches if h["rgb_sha256"] in family]
    unresolved = [h for h in matches if not h.get("resolved", True) and h["permitted"]
                  and any(a["rgb_sha256"] in family for a in h["attachments"])]
    failed = (any(r.get("error") for r in trace.get("rounds", []))
              or (route != actions.F and trace["attempted"] and "ranking" not in trace))

    def useful(hit):
        rgb = hit["rgb_sha256"]
        return hit.get("cell") is not None and hit["bbox_xyxy"] in family.get(rgb, [])

    region = [h for h in hits if useful(h)]
    photo_hit = YES if hits else UNKNOWN if unresolved or failed else NO
    region_hit = YES if region else UNKNOWN if failed else NO
    if not cell["present"]:
        require(not hits and not unresolved, "removed_photo_hit")
        photo_hit = region_hit = NO
    selected = [h for h in trace["selected"] if h["rgb_sha256"] in family]
    detail = [h for h in selected if useful(h)]

    def received(items):
        if not items:
            return NO
        return YES if any(final.get(h["display_id"]) == YES for h in items) else UNKNOWN

    answer = result.get("answer") or {}
    citations = answer.get("citations", [])
    cited = [h for h in selected if h["display_id"] in citations]
    label = case["answers"][cell["condition"]]
    # Resolve distinct presentation IDs back to sources only for the structured endpoint.
    sources = {h["display_id"]: h["evidence_id"] for h in trace["selected"]}
    used = answer.get("observation_ids", [])
    ids = [sources.get(key, key) for key in used]
    normalized = {**result, "answer": {**answer, "observation_ids": ids}}
    correct = diag.evaluation.structured_correct(q, label, normalized) if answer else None
    # A record ID alone cannot substantiate the selected page of a multi-image source.
    if correct and label["assessment"] == "earliest_presence":
        if ids[0] in {key for (key, _), rgb in links(search).items() if rgb in family}:
            correct = any(h["display_id"] == used[0] for h in cited)
    first = trace.get("shortlist")
    survival = (diag.state(bool(set(first).intersection(family))) if first is not None
                else UNKNOWN) if route == "hierarchical" and cell["eligible"] else NA
    # The first gap concerns this archive target only. Independent or local support can still win.
    gaps = ((not cell["present"], "archive_absent"), (not cell["eligible"], "ineligible"),
            (not oracle and not trace["attempted"], "skipped_search"), (failed, "search_error"),
            (survival == NO, "shortlist"), (not hits and unresolved, "unresolved_attachment"),
            (not oracle and not hits, "outside_k"), (not selected, "not_selected"),
            (received(selected) != YES, "unconfirmed_delivery"),
            (not detail, "no_verified_detail"), (received(detail) != YES, "unconfirmed_detail"),
            (not answer, "no_answer"), (not cited, "not_cited"))
    return {"archive_present": cell["present"], "eligible": cell["eligible"],
            "first_gap": next((reason for gap, reason in gaps if gap), None),
            "searched": trace["attempted"], "shortlist_survival": survival,
            "first_stage_loss": survival == NO, "photo_hit": NA if oracle else photo_hit,
            "useful_region_hit": NA if oracle else region_hit,
            "photo_rank": (next((h["rank"] for h in trace.get("ranking", matches)
                                 if h["rgb_sha256"] in family), None) if not oracle else None),
            "useful_rank": next((h["rank"] for h in trace.get("ranking", [])
                                 if useful(h)), None),
            "unresolved_attachments": [h["evidence_id"] for h in unresolved],
            "selected": bool(selected), "photo_delivered": received(selected),
            "final_receipts": final,
            "cited_inputs_received": {k: final.get(k, UNKNOWN) for k in citations},
            "detail_delivered": received(detail), "target_cited": bool(cited) if answer else None,
            "cited_after_receipt": received(cited), "legibility": "unreviewed",
            "semantic_support": "unreviewed" if answer and citations else NA,
            "structured_correct": correct, "citations": citations, "answer": answer or None,
            "abstained": result["status"] == "abstained", "error": result.get("error")}


def read_route(base, cell, case, route, q, search, fp):
    folder = base / route
    result = read_json(folder / "result.json")
    exposure = read_json(folder / "exposure.json")
    contract = cell["public"]["contract"]
    require(result["question_id"] == q["question_id"]
            and result["costs"] == read_json(folder / "costs.json")
            and result["condition"] == (actions.F if route == actions.F else actions.MODE)
            and not result.get("resumed_from"), "incompatible_grid_trajectory")
    prepared, local, common, support = runner._prepare(q, None, fp, contract["protocol"])
    require(all(exposure["evidence"][k] == v for k, v in local.items()), "changed_local_input")

    def read(path, expected=None):
        return runner.qa.read_bound(path, fp, expected)

    actions.verify_context(contract, result, folder, read)
    if route == actions.F:
        for n, tool in enumerate(exposure["tools"], 1):
            require(read(folder / f"retrieval-{n:02d}.json") == tool, "different_f_tool")
        trace = native_trace(search, q, cell["public"], exposure)
    else:
        trace = read(folder / "ranking.json")
        verify_visual(cell, route, q, search, folder, trace, result, exposure, fp)
    if result.get("answer"):
        raw = read(folder / "final_raw.json")
        answer = runner.validate_answer(raw, q, exposure["evidence"], prepared, common, support,
                                        contract["protocol"])
        last = result["costs"]["calls"][-1]
        call = read(folder / "calls" / Path(last["artifact"]).name, last["sha256"])
        require(last["role"] == "qwen" and call["response"]["status"] == "ok"
                and runner.parse_reply(call["response"]["text"]) == raw and answer == result["answer"],
                "answer_without_final_call")
        if route == actions.F:
            actions.verify(contract, q, prepared, search, folder, exposure, result, raw, answer, fp)
        else:
            scope = runner.policy.checked_choice(contract, runner.policy.D, q, prepared)
            check = runner.template.check(q, prepared, scope, exposure["evidence"],
                                          call["request"]["messages"])
            actions.validate_final(answer, check, exposure["evidence"])
    calls, final, crops = deliveries(folder, result, exposure, search, trace, cell, fp, q, local)
    measured = costs.case_costs(result, folder, read)
    ledger = result["costs"]
    measured.pop("calls")
    measured.update(charged={k: v for k, v in ledger.items() if k.startswith("budget_")},
                    repeated_images=ledger["repeated_images"],
                    presented_images=ledger["presented_images"],
                    displayed_crops=crops, source_costs=result.get("source_costs"),
                    timeout=any(word in str(result.get("error", "")).lower()
                                for word in ("timeout", "deadline", "time budget")))
    return {"question_id": q["question_id"], "physical": cell["physical"], "condition": route,
            "snapshot": cell["condition"], "status": result["status"],
            "public_sha256": digest(cell["public"]),
            "calls": calls, "costs": measured, "trace": trace,
            **score(cell, case, route, trace, result, final, q, search)}


def measure(rows, name):
    """Eligible-target recall keeps unresolved/lost calls explicit, including in its denominator."""
    eligible = [r for r in rows if r["eligible"]]
    known = [r for r in eligible if r[name] in (YES, NO)]
    groups = defaultdict(list)
    for row in known:
        groups[row["physical"]].append(int(row[name] == YES))
    return {"hits": sum(row[name] == YES for row in eligible), "denominator": len(eligible),
            "unknown": len(eligible) - len(known), "known_buildings": len(groups),
            "building_mean_known": float(np.mean([np.mean(g) for g in groups.values()]))
            if groups else None}


def paired(rows, first, second, field):
    left = diag.by_question([r for r in rows if r["condition"] == first], "left")
    right = diag.by_question([r for r in rows if r["condition"] == second], "right")
    require(left.keys() == right.keys(), "unpaired_grid_results")
    groups, missing = defaultdict(list), []
    for key, a in left.items():
        b = right[key]
        require(a["physical"] == b["physical"] and a["snapshot"] == b["snapshot"]
                and a["public_sha256"] == b["public_sha256"], "unmatched_grid_inputs")
        if field == "structured_correct":
            x, y = a[field], b[field]
        elif not a["eligible"]:
            continue
        else:
            x, y = [r[field] == YES if r[field] in (YES, NO) else None for r in (a, b)]
        if x is None or y is None:
            missing.append(key)
        else:
            groups[a["physical"]].append(int(y) - int(x))
    by_building = {k: float(np.mean(v)) for k, v in groups.items()}
    return {"first": first, "second": second, "measure": field, "missing_ids": missing,
            "questions": sum(map(len, groups.values())), "by_building": by_building,
            "second_minus_first": float(np.mean(list(by_building.values()))) if groups else None}


def summarize(rows, manifest):
    summary = {}
    outcomes = ("archive_present", "eligible", "searched", "shortlist_survival",
                "first_stage_loss", "selected", "photo_delivered", "detail_delivered",
                "target_cited", "structured_correct", "abstained")
    for name in SNAPSHOTS:
        subset = [r for r in rows if r["snapshot"] == name]
        groups = {}
        for route in ROUTES:
            part = [r for r in subset if r["condition"] == route]
            groups[route] = {
                "photo_recall": measure(part, "photo_hit"),
                "region_recall": measure(part, "useful_region_hit"),
                "attempted_recall": measure([r for r in part if r["searched"]], "photo_hit"),
                "first_gap": dict(Counter(r["first_gap"] for r in part if r["first_gap"])),
                "unknown": {k: sum(r[k] in (UNKNOWN, None) for r in part) for k in outcomes},
                "counts": {k: sum(r[k] is True or r[k] == YES for r in part) for k in outcomes}}
        contrasts = [paired(subset, left, right, field)
                     for n, left in enumerate(ROUTES) for right in ROUTES[n + 1:]
                     for field in ("photo_hit", "useful_region_hit", "structured_correct")]
        if name == "local_removal":
            contrasts.extend(paired(subset, route, ORACLE, "structured_correct") for route in ROUTES)
        summary[name] = {"routes": groups, "pairs": contrasts}
    public = manifest["cells"][0]["public"]
    errors = sum(r["status"] == "error" for r in rows)
    return {"status": "completed_with_errors" if errors else "completed", "rows": len(rows),
            "errors": errors, "k": public["k"], "m": public["m"], "conditions": summary,
            "costs": costs.aggregate(rows, (*ROUTES, ORACLE)),
            "oracle": [{k: row[k] for k in ("question_id", "status", "detail_delivered",
                                             "target_cited", "structured_correct")}
                       for row in rows if row["condition"] == ORACLE],
            "limitations": [
                "Scripted length counters. No real model latency, token or quality estimate.",
                "F chooses its query and opening and uses examples and the first display asset.",
                "Controls use fixed public text and automatically show a whole image or crop.",
                "A verified receipt does not establish legibility or semantic support."]}


def readback(link, out, *, expected_plan=None):
    fp = Fingerprints()
    execution = verified(link, EXECUTION, fp)
    root = Path(link["path"]).parent
    if expected_plan is not None:
        require(execution["config"]["plan"]["sha256"] == expected_plan, "incompatible_scoring_plan")
    manifest = load_plan(execution["config"]["plan"], fp)
    stages.separate(Path(out), manifest["input_sha256"], root)
    config = {"version": VERSION, "execution": link, "code": code()}
    with stage(out, REPORT, config) as (journal, summary):
        rows = []
        for i, cell in enumerate(manifest["cells"]):
            case = manifest["cases"][cell["question_id"]]
            q, search = inputs(cell, fp, case)
            for route in routes(cell):
                rows.append(read_route(root / f"{i:04d}", cell, case, route, q, search, fp))
        require(read_json(root / "roster.json") == [
            {"question_id": r["question_id"], "snapshot": r["snapshot"], "route": r["condition"],
             "status": r["status"]} for r in rows], "changed_grid_roster")
        fp.verify()
        write_json(journal.out / "results.private.json", rows)
        summary.update(summarize(rows, manifest))
    return summary


def synthetic(out, shortlist, progress):
    fixture = importlib.import_module(".2026-12-25_www_grid_fixture", __package__)
    config = {"version": VERSION, "code": code(), "m": shortlist, "seed": 8, "models_executed": False}
    with stage(out, "www_grid_fixture", config, progress) as (journal, summary):
        root = journal.out
        spec = fixture.fixture(root / "inputs", shortlist)
        prepare(spec, root / "plan", synthetic=True)
        execute(plan.reference(root / "plan/run.json"), root / "execution",
                fixture.ScriptedPool, progress)
        report = readback(plan.reference(root / "execution/run.json"), root / "report")
        summary.update(status=report["status"], rows=report["rows"], errors=report["errors"],
                       k=report["k"], m=report["m"], report=str(root / "report/summary.json"),
                       local_removal=report["conditions"]["local_removal"]["routes"],
                       oracle=report["oracle"])
    return summary


def command(args, progress=None):
    out = Path(args.out).expanduser().resolve()
    require(bool(args.spec) == args.plan_only and (args.synthetic or args.shortlist is None),
            "use_approved_spec_with_plan_only_or_synthetic_or_readback")
    require(args.readback or args.expect_plan_sha256 is None, "expected_plan_only_for_readback")
    if args.synthetic:
        return synthetic(out, 1 if args.shortlist is None else args.shortlist, progress)
    if args.spec:
        return prepare(Path(args.spec).expanduser().resolve(), out)
    return readback(plan.reference(Path(args.readback).expanduser().resolve()), out,
                    expected_plan=args.expect_plan_sha256)
