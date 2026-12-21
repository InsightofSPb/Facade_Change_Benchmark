"""Two procedural photographic questions. Only the existing synthetic Jina space."""
from __future__ import annotations

import importlib
import json

from PIL import Image

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json

demo = importlib.import_module(".2026-11-15_www_demo", __package__)
plan = importlib.import_module(".2026-12-18_www_intervention_plan", __package__)
archive, runner, qa = plan.archive, plan.runner, plan.qa


class ScriptedPool(demo.SyntheticPool):
    """Pick the earliest red image, including the deliberately wrong detail."""
    def call(self, role, payload):
        response = self.respond(role, payload)
        for field in plan.diag.factual.costs.FIELDS:
            response["usage"].setdefault(field, 0)
        return response

    def respond(self, role, payload):
        if role == "jina":
            return super().call(role, payload)
        meta, images = runner.template.request_blocks(payload["messages"])
        red = []
        for name, path in images.items():
            with Image.open(path) as image:
                if image.getpixel((0, 0))[0] == 255:
                    row = meta[name]
                    red.append((row.get("date") or row["observation_date"]["start"], name))
        answer = {"type": "final", "decision": "insufficient_data", "answer_text": "Недостаточно данных.",
                  "citations": [], "observation_ids": [], "date_interval": None, "boxes": [],
                  "limitations": ["На доступных фотографиях признак неразличим."]}
        if red:
            date, name = min(red)
            answer.update(decision="earliest_presence", answer_text="Признак виден к " + date,
                          citations=[name], observation_ids=[name], limitations=[],
                          date_interval={"start": date, "end": date, "precision": "year", "uncertain": True})
        return {"status": "ok", "text": json.dumps(answer, ensure_ascii=False),
                "usage": {"model_calls": 1, "input_tokens": 32, "output_tokens": 60, "images": len(images)},
                "generation": {"actual_output_tokens": 60, "max_new_tokens": payload["max_new_tokens"],
                               "reached_max_new_tokens": False}}


def fixture(root, *, images=1, conditions=("photos_only",), diagnose=plan.diag.diagnose):
    """Produce an original run and detached synthetic approval, never a real review."""
    _, package, config = demo.fixture(root / "fixture")
    data = read_json(package)
    photo, = data["records"]
    source = read_json(root / "fixture/candidates/candidates.json")
    rows, decisions, records, cases = [], [], [], []
    families = {}

    def image(name, red):
        path = root / (name + ".png")
        Image.new("RGB", (10, 10), (255 if red else 0, len(families), 80)).save(path)
        return path

    for n, region in enumerate(("earliest", "change")):
        qid = "q" + str(n)
        row = next(r for r in source["candidates"] if r["region_id"] == region)
        row.update(question_id=qid, task="earliest_evidence",
                   question="Какое самое раннее датированное свидетельство повреждения этого участка доступно?")
        rows.append(row)
        for obs in row["observations"]:
            key = obs["observation_id"]
            path = image(key, n == 1 or obs["date"] == "2009")
            obs.update(rgb_path=str(path), rgb_sha256=sha256(path))
            families[key] = {"family": key, "detail": "panel", "sha256": sha256(path)}
        old, recent = sorted(row["observations"], key=lambda o: o["date"])
        local, later = old["observation_id"], recent["observation_id"]
        label = {"assessment": "earliest_presence", "question_scope": "frozen_collection",
                 "earliest_observation_id": local, "present_by": "2009", "onset": "unknown",
                 "observability": "visible", "archival_stratum": True, "reference_answer": "PRIVATE_CANARY"}
        decisions.append({"question_id": qid, "expected_revision": 0, "reviewer": "fixture",
                          "status": "approved", "private_notes": "PRIVATE_NOTES", "label": label})
        mirror, other = "c" + qid, "a" + qid
        background = ["b" + qid] if n else []
        for key in [mirror, other, *background]:
            if key == mirror:
                path = root / (local + ".png")
                families[key] = dict(families[local])
            else:
                path = image(key, n == 0 or key in background)
                families[key] = {"family": key, "detail": "cornice" if key == other else "window"}
            date = "2009" if key == mirror else "2011"
            asset = {**photo["assets"][0], "path": path.name, "sha256": sha256(path)}
            records.append({**photo, "evidence_id": key, "building_id": row["building_id"],
                            "view_id": row["view_id"], "assets": [asset],
                            "source_page_url": "https://example.invalid/" + key,
                            "source_text": "Plate " + key, "publication_date": "2012", "available_at": "2012",
                            "observation_date": {**photo["observation_date"], "start": date, "end": date}})
        claims = {later: "2015"} if n else {}
        removed = {"claims": claims, "refusals": [] if claims else ["insufficient_data"]}
        original = {"claims": {local: "2009"}, "refusals": []}
        moved = {"claims": {mirror: "2009"}, "refusals": []}
        cases.append({"question_id": qid, "physical_building_id": row["building_id"], "detail": "panel",
                      "local_target": local, "archive_target": mirror, "background": background,
                      "task_dates": ["2015"], "alternatives": list(claims), "distractor": other,
                      "aliases": ["Plate " + mirror, "Copper marker " + qid],
                      "rubrics": {"Original": original, "Relocated": moved, "Removed": removed,
                                  "Distractor": removed, "Restored": original, "Oracle": moved}})

    candidates = root / "candidates.json"
    write_json(candidates, {**source, "candidates": rows})
    write_json(root / "decisions.json", {"candidate_sha256": sha256(candidates), "decisions": decisions})
    write_json(root / "exposure.json", {"kind": "www_exposure_audit", "buildings": [
        {"building_id": row["building_id"], "cohort": "development", "reason": "fixture"} for row in rows]})
    metrics = plan.diag.evaluation
    metrics.curation.inventory(root / "fixture/inputs/histories", root / "inventory",
                               candidates_path=candidates, exposure_path=root / "exposure.json")
    qa.review(candidates, root / "decisions.json", root / "review", reviewed_gallery_only=True)
    qa.export(root / "review/reviewed.json", root / "public")
    write_json(root / "package.json", {**data, "records": records})
    archive.import_archive(root / "package.json", root / "archive")
    index = root / "index/index.json"
    archive.index_archive(root / "archive/corpus.json", config, index.parent,
                          synthetic=True, pool_factory=demo.SyntheticPool)
    protocol, budgets = runner.protocol_config(config, {"max_local_images": 2, "max_archive_images": images,
                                                        "max_archive_records": 2})
    questions, answers = root / "public/questions.json", root / "public/answers.private.json"
    options = dict(archive_index=index, conditions=conditions, protocol=protocol, synthetic=True)
    metrics.plan(questions, answers, root / "inventory/inventory.json", config, root / "plan", **options)
    runner.run(questions, config, root / "inference", pool_factory=ScriptedPool, **options)
    metrics.score(questions, answers, root / "inference", root / "plan/plan.private.json", root / "score")
    diagnose(root, root.parent / "audit")
    pool = archive.ArchiveSearch(index, config, Fingerprints(), synthetic=True)
    bindings = {}
    for case, row in zip(cases, rows):
        key = case["archive_target"]
        case["sources"] = {o["observation_id"]: families[o["observation_id"]] for o in row["observations"]}
        for name, record in pool.records.items():
            case["sources"][name] = {**families[name], "sha256": digest(record)}
        path = root / (key + ".json")
        write_json(path, plan.corpus_for(pool, sorted([key, *case["background"]])))
        bindings[case["question_id"]] = {
            "archive_corpus_sha256": sha256(path), "archival_status": "verified_useful",
            "supporting_evidence_ids": [key], "oracle_evidence_id": key,
            "asset_sha256": plan.controls.photo_hash(pool.records[key]),
            "record_sha256": digest(pool.records[key]),
        }
    path = root / "cases.json"
    write_json(path, {"version": plan.VERSION, "cohort": "procedural", "cutoff": data["knowledge_cutoff"],
                      "parent": plan.reference(root / "inference/run.json"), "pool": plan.reference(index),
                      "diagnosis": plan.reference(root.parent / "audit/diagnosis.private.json"),
                      "answers": plan.reference(root / "public/answers.private.json"),
                      "review": plan.reference(root / "review/reviewed.json"),
                      "protocol": protocol, "budgets": budgets, "cases": cases})
    write_json(path.with_suffix(".approval.json"), {"spec_sha256": sha256(path), "reviewer": "fixture",
                                                  "status": "approved", "bindings": bindings})
    return path
