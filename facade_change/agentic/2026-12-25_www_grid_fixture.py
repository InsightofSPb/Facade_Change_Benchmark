"""Procedural G1 photos and pixel-sensitive offline WWW workers."""
import importlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from ..history_features import Fingerprints, digest
from ..io import read_json, sha256, write_json
from . import models

demo = importlib.import_module(".2026-11-15_www_demo", __package__)
archive = demo.archive
runner = demo.runner


class GridPool(models.ModelPool):
    """Exercise real keys, cache and resource checks. Replace only worker dispatch."""

    def _activate(self, role, deadline):
        assert role == "jina"
        resource = Path(self.models[role]["source_root"]) / "fixture.bin"
        self.provenance = {"resources": [{"path": str(resource), "sha256": sha256(resource)}]}
        return self, 0

    def request(self, request, deadline):
        extra = {}
        if "image_paths" in request:
            image, info = archive._image(request["image_paths"][0], 1000)
            vector = [float(np.asarray(image)[:, :, 0].mean()), 100.]
            extra["image_inputs"] = [info]
        elif request.get("task") == "retrieval.query":
            vector = [1., 0.]
        else:
            vector = [-float(len(request["texts"][0])), 100.]
        space = {"model": "synthetic", "revision": "red-mean-v1", "representation": "joint_image_text",
                 "dimensions": 2, "preprocessing": {"native": True}}
        return {"status": "ok", "vectors": [vector], "provenance": self.provenance,
                "usage": {"model_calls": 1}, "space": space, **extra}


def grid_fixture(root, seed, *, comparison=False):
    questions, package, _ = demo.fixture(root / "fixture")
    question = {**read_json(questions)["questions"][-1], "question": "Покажи архивное фото"}
    source = read_json(package)
    template = source["records"][0]
    pixels = np.random.default_rng(seed).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    pixels[:, :, 0] = 0
    pixels[2:, 3:, 0] = 240

    def asset(name, red=None, compression=6):
        rgb = pixels.copy()
        if red is not None:
            rgb[:, :, 0] = red
        path = root / (name + ".png")
        Image.fromarray(rgb).save(path, compress_level=compression)
        return {**template["assets"][0], "path": path.name, "sha256": sha256(path),
                "width": 7, "height": 5}

    strong, cover, other = asset("strong"), asset("cover", 120), asset("other", 255)
    pages = [{**asset("alternate", 120, 0), "page_index": 1}, {**strong, "page_index": 2}]
    source["records"] = [
        {**template, "evidence_id": "z-copy", "assets": [asset("copy")]},
        {**template, "evidence_id": "m-pages", "assets": pages, "record_type": "image_in_document",
         "parent_evidence_id": "p-doc", "title": "Permitted page"},
        {**template, "evidence_id": "a-cover", "assets": [cover]},
        {**template, "evidence_id": "p-doc", "record_type": "document", "assets": [],
         "access_status": "metadata_only", "observation_date": {
             "start": None, "end": None, "precision": "mixed_document", "basis": None}},
    ]
    if comparison:
        source["records"][1]["source_text"] = "Source caption cobalt-7615"
        source["records"].append({
            **source["records"][1], "evidence_id": "00-denied",
            "assets": [{**strong, "page_index": 99}], "title": "Restricted alias",
            "rights": {"statement": "restricted", "url": None},
            "observation_date": {**template["observation_date"], "start": "2008", "end": "2008"}})
    (root / "fixture.bin").write_bytes(b"synthetic-resource-A")
    write_json(root / "settings.json", {"cache_root": str(root / "cache"),
               "models": {"jina": {"device": "cpu", "source_root": str(root)}}})
    write_json(root / "package.json", source)
    archive.import_archive(root / "package.json", root / "archive")
    return question, source, pixels, other


class ScriptedPool(GridPool):
    """Only public blocks are visible to the answer script. Count characters, not real tokens."""

    def _activate(self, role, deadline):
        if role == "jina":
            return super()._activate(role, deadline)
        assert role == "qwen"
        self.provenance = {"model": "scripted-red-v1", "resources": [
            {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))}]}
        return self, 0

    def request(self, request, deadline):
        if request["op"] == "embed":
            response = super().request(request, deadline)
            response["usage"]["input_tokens"] = len(request["texts"][0])
            return response
        messages = request["messages"]
        initial = json.loads(messages[1]["content"][0]["text"])
        options = json.loads(messages[-1]["content"][0]["text"])
        allowed = options["action_contract"]
        meta, _ = runner.template.request_blocks(messages)
        receipts, visible = [], []
        for message in messages:
            for block in message["content"]:
                if block["type"] != "image":
                    continue
                image, info = archive._image(block["path"], 1000)
                receipts.append(info)
                key = block["evidence_id"]
                row = meta[key]
                date = row.get("date") or row["observation_date"]["start"]
                if date and np.asarray(image)[:, :, 0].max() >= 220:
                    visible.append((date, key))
        final = {"type": "final", "decision": "insufficient_data",
                 "answer_text": "Недостаточно данных.",
                 "citations": [], "observation_ids": [], "boxes": [], "date_interval": None,
                 "limitations": ["На показанных снимках деталь не различима."]}
        if visible:
            date, key = min(visible)
            final.update(decision="earliest_presence", answer_text="Красная деталь различима.",
                         citations=[key], observation_ids=[key], limitations=[],
                         date_interval={"start": date, "end": date,
                                        "precision": "year", "uncertain": True})
        elif "open_source" in allowed:
            final = {"type": "open_source", "evidence_id": allowed["open_source"]["evidence_id"][0]}
        elif "search_archive" in allowed and not options["archive_state"]["searches_performed"]:
            final = {"type": "search_archive", "query": initial["question"]}
        text = json.dumps(final, ensure_ascii=False)
        size = len(json.dumps(messages, ensure_ascii=False))
        examples = messages[0]["content"][0]["text"] == runner.actions.prompt(runner.actions.F)
        return {"status": "ok", "text": text, "provenance": self.provenance, "image_inputs": receipts,
                "processing": {"counter": "scripted_length", "input_tokens": size,
                               "example_tokens": len(runner.actions.example_set()["block"])
                               if examples else 0},
                "generation": {"actual_output_tokens": len(text), "reached_max_new_tokens": False},
                "usage": {"model_calls": 1, "input_tokens": size, "output_tokens": len(text),
                          "images": len(receipts)}}


def fixture(root, m=1, *, later=False, cache_full=False):
    """Build two independent G1 indexes before entering the zero-call planning phase."""
    g2 = importlib.import_module(".2026-12-25_www_grid", __package__)
    root.mkdir()
    seed = 8
    q, _, pixels, _ = grid_fixture(root, seed, comparison=True)
    config = demo.defaults()
    config.update(cache_root=None, models={
        "jina": {"device": "cpu", "source_root": str(root), "max_text_tokens": 512},
        "qwen": {"device": "cpu", "seed": seed, "do_sample": False, "enable_thinking": False,
                 "max_input_tokens": 24000, "max_new_tokens": 1024, "max_images": 8}})
    config["budgets"].update(max_input_tokens=24000, max_total_input_tokens=120000, max_map_images=1)
    # load_config resolves a cache root for model options. Inference and removed snapshots are uncached.
    write_json(root / "config.json", {**config, "cache_root": str(root / "cache")})
    original = root / "archive/corpus.json"
    archive.index_archive(original, {**config, "cache_root": str(root / "cache")}, root / "g1",
                          image_grid=[2, 2], pool_factory=GridPool, synthetic=True)
    index = g2.plan.reference(root / "g1/index.json")
    search = g2.open_grid(index, config, archive.identity.Identities(), Fingerprints(), True)
    photo = archive._rgb_hash(pixels)
    g2.require(g2.links(search)["m-pages", 1] == photo, "missing_fixture_attachment")
    case = {"question_id": q["question_id"], "physical_building_id": q["building_id"],
            "target": {"evidence_id": "m-pages", "asset_index": 1,
                       "sha256": sha256(root / "strong.png"), "bbox_xyxy": [3, 2, 7, 5]},
            "useful": {photo: [[3, 2, 7, 5]]}, "clues": ["cobalt-7615"],
            "exclude": [], "local_family": ["loc-09"]}
    reduced = g2.filtered(search.corpus, g2.links(search), {photo}, ["cobalt7615"])
    clean = root / "reduced"
    (clean / "assets").mkdir(parents=True)
    for row in reduced["records"]:
        for asset in row["assets"]:
            path = clean / asset["path"]
            if not path.exists():
                shutil.copyfile(search.root / asset["path"], path)
    write_json(clean / "corpus.json", reduced)
    reduced_config = {**config, "cache_root": str(root / "removed-cache") if cache_full else None}
    archive.index_archive(clean / "corpus.json", reduced_config, root / "g1-reduced",
                          image_grid=[2, 2], pool_factory=GridPool, synthetic=True)
    case["full_index"] = g2.plan.reference(root / "g1-reduced/index.json")

    # Two local copies, one independently retained later observation on the same native grid.
    keep = np.random.default_rng(seed + 1).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    keep[:, :, 0] = 45
    if later:
        keep[1, 1, 0] = 230
    Image.fromarray(keep).save(root / "loc-15.png")
    anchor = sha256(root / "loc-15.png")
    q.update(task="earliest_evidence", split="val",
             question="Когда впервые видна красная деталь на доступных снимках?")
    q["frame"].update(shape=[5, 7], anchor_bbox_xyxy=[0, 0, 7, 5], anchor_sha256=anchor)
    template = q["observations"][0]
    q["observations"] = []
    support = root / "support.npy"
    np.save(support, np.ones((5, 7), bool), allow_pickle=False)
    observations = [("loc-09", "2009", pixels), ("loc-09b", "2009", pixels),
                    ("loc-15", "2015", keep)]
    for key, date, data in observations:
        path = root / (key + ".png")
        if not path.exists():
            Image.fromarray(data).save(path, compress_level=0 if key == "loc-09b" else 6)
        geometry = {"source_to_crop": np.eye(3).tolist(), "crop_to_source": np.eye(3).tolist(),
                    "crop_shape": [5, 7], "anchor_sha256": anchor}
        q["observations"].append({**template, "observation_id": key, "date": date, "available_at": date,
                                  "rgb_path": str(path), "rgb_sha256": sha256(path),
                                  "geometry": geometry,
                                  "support_path": str(support), "support_sha256": sha256(support)})
    public = read_json(root / "fixture/questions.json")
    write_json(root / "questions.json", {**public, "questions": [q]})
    required = {"assessment": "earliest_presence", "earliest_observation_id": "m-pages",
                "present_by": "2009", "equivalent_observation_ids": ["z-copy"]}
    case["answers"] = {
        "intact": {**required, "equivalent_observation_ids": ["z-copy", "loc-09", "loc-09b"]},
        "local_removal": required,
        "full_removal": ({"assessment": "earliest_presence", "earliest_observation_id": "loc-15",
                          "present_by": "2015"} if later else {"assessment": "insufficient_evidence"})}
    spec = root / "spec.private.json"
    write_json(spec, {"version": g2.VERSION, "seed": seed, "k": 1, "m": m, "slots": 1,
                      "config": g2.plan.reference(root / "config.json"), "identity": None,
                      "index": index, "questions": g2.plan.reference(root / "questions.json"),
                      "cases": [case]})
    write_json(spec.with_suffix(".approval.json"), {
        "status": "approved", "reviewer": "procedural-fixture", "spec_sha256": sha256(spec)})
    return spec
