"""CPU contracts only. Fake workers/processors are not a real model smoke."""
import copy
import fnmatch
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from types import SimpleNamespace

import numpy as np
from PIL import Image

from facade_change.agentic.models import DEFAULTS, ModelPool, WorkerError, _Worker
from facade_change.agentic.model_worker import Adapter, DinoAdapter, JinaAdapter, QwenAdapter, SAM3Adapter, _image, _snapshot, serve


class FakeWorker:
    made = []
    replies = []

    def __init__(self, role, options, log_dir, deadline):
        self.role, self.options, self.closed = role, options, False
        self.log_path = Path(log_dir) / "fake.log"
        self.requests = []
        self.provenance = {"test_double": True}
        self.made.append(self)

    def request(self, payload, deadline):
        self.requests.append(copy.deepcopy(payload))
        if self.replies:
            value = self.replies.pop(0)
            if isinstance(value, Exception):
                raise value
            return copy.deepcopy(value)
        return {"status": "ok", "text": "contract test double", "provenance": {"test_double": True},
                "usage": {"model_loads": 1 if len(self.requests) == 1 else 0, "model_calls": 1,
                          "input_tokens": 10, "output_tokens": 3, "images": 2}}

    def close(self):
        self.closed = True


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = self.root / "image.png"
        Image.new("RGB", (16, 16), "red").save(self.image)
        FakeWorker.made, FakeWorker.replies = [], []
        self.patch = patch("facade_change.agentic.models._Worker", FakeWorker)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def payload(self, text="compare", **extra):
        return {"op": "generate", "messages": [{"role": "user", "content": [
            {"type": "text", "text": text}, {"type": "image", "path": str(self.image)}]}],
            "geometry": {"crop_to_observation": [[1, 0, 2], [0, 1, 3], [0, 0, 1]]}, **extra}

    def pool(self, **kwargs):
        return ModelPool({role: {"python": sys.executable} for role in ("qwen", "sam3", "jina")},
                         self.root / "logs", **kwargs)

    def test_sequential_handoff_replays_cpu_messages(self):
        with self.pool() as pool:
            message = self.payload()
            pool.call("qwen", message)
            pool.call("sam3", {"op": "check"})
            pool.call("qwen", message)
            self.assertEqual([w.role for w in FakeWorker.made], ["qwen", "sam3", "qwen"])
            self.assertTrue(FakeWorker.made[0].closed)
            self.assertTrue(FakeWorker.made[1].closed)
            self.assertEqual(FakeWorker.made[0].requests[0]["messages"], FakeWorker.made[2].requests[0]["messages"])
        self.assertTrue(all(w.closed for w in FakeWorker.made))
        records = [json.loads(line) for line in (self.root / "logs" / "pool.jsonl").read_text().splitlines()]
        lifecycle = [row for row in records if row["event"].startswith("worker_")]
        self.assertEqual([row["event"] for row in lifecycle],
                         ["worker_started", "worker_released", "worker_started", "worker_released", "worker_started", "worker_released"])
        self.assertEqual([row["role"] for row in lifecycle], ["qwen", "qwen", "sam3", "sam3", "qwen", "qwen"])
        self.assertEqual(lifecycle[1]["reason"], "gpu_handoff")
        self.assertTrue(all(row["timestamp_utc"] and "pid" in row for row in lifecycle))
        self.assertEqual(len({row["event_id"] for row in records}), len(records))

    def test_parent_progress_observer_cannot_change_inference_or_worker_stdout(self):
        observed, start_worker_counts, stdout = [], [], io.StringIO()
        payload = self.payload()
        original = copy.deepcopy(payload)
        with self.pool() as pool, redirect_stdout(stdout):
            def observer(event, **values):
                observed.append((event, copy.deepcopy(values)))
                if event == "pool_model_requested":
                    start_worker_counts.append(len(FakeWorker.made))
                # Broken terminal/callback is diagnostic, never a model failure.
                values.clear()
                raise OSError("closed terminal")
            pool.progress = observer
            result = pool.call("qwen", payload)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(payload, original)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(start_worker_counts, [0])
        self.assertEqual(observed[0][0], "pool_model_requested")
        returned = next(value for event, value in observed if event == "pool_model_returned")
        self.assertEqual(returned["usage"]["input_tokens"], 10)
        self.assertEqual(returned["usage"]["output_tokens"], 3)
        self.assertGreaterEqual(returned["elapsed_seconds"], 0)
        self.assertNotIn("text", returned)
        self.assertNotIn("provenance", returned)
        with self.pool() as pool:
            pool.progress = lambda event, **values: observed.append((event, values))
            with self.assertRaisesRegex(ValueError, "Model request must be an object"):
                pool.call("qwen", [])
        returned = [value for event, value in observed if event == "pool_model_returned"][-1]
        self.assertEqual(returned["error"], "ValueError: Model request must be an object")

    def test_resident_pair_does_not_keep_third_heavy_model(self):
        with self.pool(gpu_mode="resident") as pool:
            pool.call("qwen", self.payload())
            pool.call("sam3", {"op": "check"})
            self.assertFalse(any(w.closed for w in FakeWorker.made))
            pool.call("qwen", self.payload("second"))
            self.assertEqual(len(FakeWorker.made), 2)
            pool.call("jina", {"op": "embed", "texts": ["crack"]})
            self.assertTrue(all(w.closed for w in FakeWorker.made[:2]))

    def test_bounded_request_can_decline_oom_retry(self):
        FakeWorker.replies = [{"status": "error", "error": {"code": "out_of_memory"},
                               "usage": {"model_calls": 1}}]
        with self.pool() as pool:
            result = pool.call("qwen", self.payload(retry_oom=False))
        self.assertEqual((result["status"], result["usage"]["retries"]), ("error", 0))
        self.assertEqual(len(FakeWorker.made), 1)
        self.assertNotIn("retry_oom", FakeWorker.made[0].requests[0])

    def test_oom_retries_identical_request_once_and_counts_both(self):
        FakeWorker.replies = [
            {"status": "error", "error": {"code": "out_of_memory", "message": "test OOM"},
             "usage": {"model_loads": 1, "model_calls": 1, "input_tokens": 10,
                       "memory": {"peak_allocated_bytes": 100, "peak_reserved_bytes": 200, "free_bytes": 30}}},
            {"status": "error", "error": {"code": "out_of_memory", "message": "test OOM again"},
             "usage": {"model_loads": 1, "model_calls": 1, "input_tokens": 10,
                       "memory": {"peak_allocated_bytes": 110, "peak_reserved_bytes": 190, "free_bytes": 50}}}]
        with self.pool() as pool:
            result = pool.call("qwen", self.payload())
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["usage"]["retries"], 1)
        self.assertEqual(result["usage"]["model_loads"], 2)
        self.assertEqual(result["usage"]["input_tokens"], 20)
        self.assertEqual(result["usage"]["peak_allocated_bytes"], 110)
        self.assertEqual(result["usage"]["peak_reserved_bytes"], 200)
        self.assertEqual(result["usage"]["min_free_bytes"], 30)
        self.assertEqual(len(FakeWorker.made), 2)
        left, right = [dict(w.requests[0]) for w in FakeWorker.made]
        left.pop("timeout_seconds"); right.pop("timeout_seconds")
        self.assertEqual(left, right)
        self.assertTrue(all(w.closed for w in FakeWorker.made))

    def test_cache_binds_image_geometry_prompt_config_and_artifacts(self):
        with self.pool(cache_dir=self.root / "cache") as pool:
            first = pool.call("qwen", self.payload())
            second = pool.call("qwen", self.payload(timeout_seconds=10))
            self.assertTrue(second["cache_hit"])
            self.assertEqual(second["usage"]["model_calls"], 0)
            self.assertEqual(second["source_usage"]["model_calls"], 1)
            self.assertIsNone(first["usage"]["peak_allocated_bytes"])
            self.assertIsNone(second["source_usage"]["peak_allocated_bytes"])
            self.assertEqual(second["usage"]["peak_allocated_bytes"], 0)
            self.assertEqual(second["usage"]["peak_reserved_bytes"], 0)
            self.assertFalse(pool.call("qwen", self.payload("other prompt"))["cache_hit"])
            changed = self.payload(); changed["geometry"]["crop_to_observation"][0][2] = 4
            self.assertFalse(pool.call("qwen", changed)["cache_hit"])
            Image.new("RGB", (16, 16), "blue").save(self.image)
            self.assertFalse(pool.call("qwen", self.payload())["cache_hit"])
            pool.models["qwen"]["seed"] = 7
            self.assertFalse(pool.call("qwen", self.payload())["cache_hit"])
            self.assertFalse(first["cache_hit"])

    def test_artifact_corruption_invalidates_successful_cache(self):
        artifact = self.root / "mask.npy"
        np.save(artifact, np.zeros((1, 16, 16), bool))
        from facade_change.io import sha256
        FakeWorker.replies = [{"status": "empty", "artifacts": [{"path": str(artifact), "sha256": sha256(artifact)}], "usage": {}}]
        with self.pool(cache_dir=self.root / "cache") as pool:
            request = {"op": "segment", "image_path": str(self.image), "text": "crack", "out": str(self.root / "out")}
            pool.call("sam3", request)
            self.assertTrue(pool.call("sam3", request)["cache_hit"])
            np.save(artifact, np.ones((1, 16, 16), bool))
            self.assertFalse(pool.call("sam3", request)["cache_hit"])

    def test_deadline_failure_is_visible_and_not_retried(self):
        FakeWorker.replies = [WorkerError("timeout", "synthetic timeout")]
        with self.pool() as pool:
            result = pool.call("qwen", self.payload(timeout_seconds=.1))
            self.assertEqual(result["error"]["code"], "timeout")
            self.assertTrue(result["usage"]["incomplete"])
            self.assertEqual(result["usage"]["retries"], 0)
            self.assertTrue(FakeWorker.made[0].closed)
            self.assertIsNone(result["usage"]["peak_allocated_bytes"])
            self.assertIsNone(result["usage"]["peak_reserved_bytes"])

    def test_startup_and_import_failures_leave_gpu_memory_unknown(self):
        with self.pool() as pool:
            with patch("facade_change.agentic.models._Worker", side_effect=WorkerError("missing_interpreter", "missing")):
                startup = pool.call("qwen", self.payload())
            self.assertEqual(startup["error"]["code"], "missing_interpreter")
            self.assertIsNone(startup["usage"]["peak_allocated_bytes"])
            self.assertIsNone(startup["usage"]["peak_reserved_bytes"])
            FakeWorker.replies = [{"status": "error", "error": {"code": "model_error", "message": "No module named torch"},
                                   "usage": {"model_loads": 0, "memory": {}}}]
            failed_import = pool.call("qwen", self.payload())
            self.assertIsNone(failed_import["usage"]["peak_allocated_bytes"])
            self.assertIsNone(failed_import["usage"]["peak_reserved_bytes"])
            self.assertTrue(FakeWorker.made[-1].closed)
            self.assertNotIn("qwen", pool.workers)


class ProcessorInputs:
    def __init__(self, tokens, images):
        self.values = {"input_ids": np.ones((1, tokens), np.int64)}
        if images:
            self.values.update(pixel_values=np.ones((1, 12)), image_grid_thw=np.array([[1, 1, 1]]))

    def __getitem__(self, name):
        return self.values[name]

    def __contains__(self, name):
        return name in self.values


class FakeProcessor:
    def __init__(self, tokens=10, materialize=True):
        self.tokens, self.materialize = tokens, materialize

    def apply_chat_template(self, messages, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        return ProcessorInputs(self.tokens, self.materialize)


class JinaTokenizer:
    """Token counting fixture that really applies the encoder's truncation policy."""
    model_max_length = 8192

    def __call__(self, texts, *, max_length=None, truncation=False, padding=False,
                 add_special_tokens=True, **kwargs):
        rows = [list(range(len(text.split()) + (2 if add_special_tokens else 0))) for text in texts]
        if truncation:
            rows = [row[:max_length] for row in rows]
        return {"input_ids": rows}


class JinaEncoder:
    """Mirrors the pinned API's instruction and default 512-token truncation."""
    instruction = "Represent the query for retrieving evidence documents: "

    def __init__(self):
        self.tokenizer = JinaTokenizer()
        self.text_model = SimpleNamespace(get_instruction_from_task=lambda task: self.instruction if task else None)
        self.encoded = []

    def encode_text(self, texts, *, task=None, batch_size=32, show_progress_bar=None,
                    convert_to_numpy=True, normalize_embeddings=True, truncate_dim=1024, **tokenizer_kwargs):
        tokenizer_kwargs.setdefault("padding", True)
        tokenizer_kwargs.setdefault("max_length", 512)
        tokenizer_kwargs.setdefault("truncation", True)
        instruction = self.text_model.get_instruction_from_task(task) or ""
        tokens = self.tokenizer([instruction + text for text in texts], **tokenizer_kwargs)["input_ids"]
        self.encoded.append({"texts": texts, "task": task, "kwargs": tokenizer_kwargs, "tokens": tokens})
        return np.ones((len(texts), truncate_dim), np.float32)


class AdapterContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.image = Path(self.temp.name) / "rgb.png"
        Image.new("RGB", (16, 16), "white").save(self.image)

    def tearDown(self):
        self.temp.cleanup()

    def qwen(self, **options):
        adapter = QwenAdapter("qwen", options)
        adapter.checked = True
        adapter.processor = FakeProcessor()
        adapter._begin()
        return adapter

    def request(self):
        return {"op": "measure", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "compare"}, {"type": "image", "path": str(self.image), "evidence_id": "e1"}]}]}

    def jina(self, **options):
        adapter = JinaAdapter("jina", options)
        adapter.model = JinaEncoder()
        adapter.provenance["space"] = {"model": "explicit-tokenization-test-double"}
        adapter._load = lambda: None
        adapter._begin()
        return adapter

    def test_jina_default_rejects_over_512_instead_of_silent_encoder_truncation(self):
        text = "word " * 600
        # The fixture exposes the pinned API's failure mode rather than ignoring kwargs.
        raw = JinaEncoder()
        raw.encode_text([text])
        self.assertEqual(len(raw.encoded[0]["tokens"][0]), 512)
        adapter = self.jina()
        with self.assertRaisesRegex(ValueError, "max_text_tokens"):
            adapter.handle({"op": "embed", "texts": [text]})
        self.assertEqual(adapter.model.encoded, [])
        self.assertEqual(adapter.usage["model_calls"], 0)

    def test_jina_explicit_longer_limit_encodes_full_text_and_counts_instruction(self):
        adapter = self.jina(max_text_tokens=768)
        result = adapter.handle({"op": "embed", "texts": ["word " * 600], "task": "retrieval.query"})
        call = adapter.model.encoded[0]
        self.assertEqual(call["kwargs"], {"max_length": 768, "truncation": False,
                                         "padding": True, "add_special_tokens": True})
        self.assertEqual(len(call["tokens"][0]), 609)
        self.assertEqual(adapter.usage["input_tokens"], 609)
        self.assertEqual(result["text_processing"]["token_lengths"], [609])
        self.assertEqual(result["text_processing"]["instruction"], JinaEncoder.instruction)
        self.assertFalse(result["text_processing"]["truncation"])
        self.assertEqual(adapter.provenance["text_processing"], result["text_processing"])

    def test_jina_instruction_overflow_is_rejected_and_limit_binds_cache(self):
        adapter = self.jina()
        text = "word " * 505  # 507 alone, 514 with retrieval instruction and special tokens.
        with self.assertRaisesRegex(ValueError, "instruction and special tokens"):
            adapter.handle({"op": "embed", "texts": [text], "task": "retrieval.query"})
        self.assertEqual(adapter.model.encoded, [])
        with ModelPool({"jina": {"python": sys.executable}}, Path(self.temp.name) / "jina-logs") as pool:
            request = {"op": "embed", "texts": ["crack"], "task": "retrieval.query"}
            default_key = pool._key("jina", request)
            pool.models["jina"]["max_text_tokens"] = 768
            self.assertNotEqual(default_key, pool._key("jina", request))

    def test_dino_live_space_matches_shared_contract_and_tracks_encoder_resources(self):
        from facade_change.agentic.retrieval import dino_embedding_space
        checkpoint = Path(self.temp.name) / "synthetic-checkpoint.pth"
        checkpoint.write_bytes(b"contract fixture, not model weights")
        source = Path(self.temp.name) / "synthetic-source"
        source.mkdir()
        (source / "model.py").write_text("# Source fingerprint fixture\n")
        adapter = DinoAdapter("dino", {"checkpoint_path": str(checkpoint), "source_root": str(source)})
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            adapter._check()
        self.assertEqual(adapter.provenance["space"], dino_embedding_space(
            adapter.contract["checkpoint_sha256"], adapter.contract["python_tree_sha256"]))
        names = {Path(row["path"]).name for row in adapter.provenance["resources"]}
        self.assertTrue({"history_features.py", "dinov2.py", "retrieval.py"}.issubset(names))
        self.assertIsNone(adapter.model)

    def test_qwen_materializes_image_objects_and_disables_thinking(self):
        adapter = self.qwen()
        result = adapter.handle(self.request())
        image = adapter.processor.messages[0]["content"][1]["image"]
        self.assertIsInstance(image, Image.Image)
        self.assertFalse(adapter.processor.kwargs["enable_thinking"])
        self.assertEqual(result["input_tokens"], 10)
        self.assertFalse(result["model_loaded"])

    def test_grayscale_archive_inputs_reach_qwen_and_jina_without_source_changes(self):
        from facade_change.io import load_rgb, sha256

        gray = np.arange(15, dtype=np.uint8).reshape(3, 5)
        exif = Image.Exif()
        exif[274] = 6
        Image.fromarray(gray).save(self.image, exif=exif)
        original_hash = sha256(self.image)
        expected = np.repeat(gray[..., None], 3, axis=2)
        with self.assertRaisesRegex(ValueError, "RGB/RGBA"):
            load_rgb(self.image)
        with self.assertRaisesRegex(ValueError, "RGB/RGBA"):
            _image(self.image, 100)
        qwen = self.qwen()
        measured = qwen.handle(self.request())
        image = qwen.processor.messages[0]["content"][1]["image"]
        self.assertEqual(image.size, (5, 3))
        np.testing.assert_array_equal(np.array(image), expected)
        self.assertIn("model_input_conversion", measured["processing"]["images"][0])
        jina = self.jina()

        def encode(images, **kwargs):
            self.assertEqual(images[0].mode, "RGB")
            np.testing.assert_array_equal(np.array(images[0]), expected)
            return np.ones((1, kwargs["truncate_dim"]), np.float32)

        jina.model.encode_image = encode
        result = jina.handle({"op": "embed", "image_paths": [str(self.image)]})
        self.assertEqual(result["image_inputs"][0]["sha256"], original_hash)
        self.assertIn("model_input_conversion", result["image_inputs"][0])
        self.assertEqual(sha256(self.image), original_hash)

    def test_grayscale_support_keeps_pixel_limits_and_rejects_high_bit_depth(self):
        Image.fromarray(np.zeros((3, 5), dtype=np.uint8)).save(self.image)
        with self.assertRaisesRegex(ValueError, "exceeds.*max_image_pixels"):
            _image(self.image, 14, allow_grayscale=True)
        Image.fromarray(np.zeros((3, 5), dtype=np.uint16)).save(self.image)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            _image(self.image, 100, allow_grayscale=True)

    def test_limits_reject_without_silent_truncation_or_resize(self):
        adapter = self.qwen(max_input_tokens=9)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            adapter.handle(self.request())
        adapter = self.qwen(max_image_pixels=100)
        with self.assertRaisesRegex(ValueError, "no implicit downscale"):
            adapter.handle(self.request())
        adapter = self.qwen(max_images=1)
        request = self.request(); request["messages"][0]["content"].append(request["messages"][0]["content"][1])
        with self.assertRaisesRegex(ValueError, "max_images"):
            adapter.handle(request)

    def test_text_paths_are_not_images_and_gt_fields_are_rejected(self):
        adapter = self.qwen()
        request = self.request(); request["messages"][0]["content"] = [{"type": "text", "text": str(self.image)}]
        with self.assertRaisesRegex(ValueError, "actual images"):
            adapter.handle(request)
        request = self.request(); request["labels"] = [[1]]
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            adapter.handle(request)
        adapter.processor = FakeProcessor(materialize=False)
        with self.assertRaisesRegex(RuntimeError, "image tensors"):
            adapter.handle(self.request())

    def test_worker_protocol_rejects_commands_and_survives_invalid_json(self):
        requests = io.StringIO('not-json\n' + json.dumps({"id": 2, "op": "shell", "command": "ls"}) + '\n')
        output = io.StringIO()
        with redirect_stderr(io.StringIO()):
            serve(requests, output)
        replies = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(replies), 2)
        self.assertTrue(all(row["status"] == "error" for row in replies))

    def test_sam_post_sigmoid_values_and_empty_output_are_preserved(self):
        class Tensor:
            def __init__(self, value): self.value = value
            def detach(self): return self
            def float(self): return Tensor(self.value.astype(np.float32))
            def cpu(self): return self
            def numpy(self): return self.value
        for count in (0, 1):
            probabilities = np.full((count, 1, 16, 16), .7, np.float32)
            state = {"masks_logits": Tensor(probabilities), "masks": Tensor(probabilities > .5),
                     "scores": Tensor(np.full(count, .8)), "boxes": Tensor(np.zeros((count, 4)))}
            processor = SimpleNamespace(set_image=lambda image: {}, set_text_prompt=lambda **kwargs: state)
            adapter = SAM3Adapter("sam3", {})
            adapter.processor = processor
            adapter._load = lambda: None
            adapter._begin()
            torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext(), bfloat16="bf16")
            out = Path(self.temp.name) / f"sam-{count}"
            with patch.dict(sys.modules, {"torch": torch}):
                result = adapter.handle({"op": "segment", "image_path": str(self.image), "text": "crack", "out": str(out)})
            self.assertEqual(result["status"], "ok" if count else "empty")
            self.assertEqual(result["native_shape"], [16, 16])
            np.testing.assert_array_equal(np.load(result["probabilities_path"]), probabilities[:, 0])
            # Applying sigmoid again would change .7 to ~.668; reject that drift.
            self.assertEqual(np.load(result["masks_path"]).dtype, np.bool_)

    def test_real_subprocess_protocol_starts_outside_cwd_without_torch(self):
        # Init imports only lightweight adapter modules. Unknown op is rejected
        # before any model import/download; this is a process contract smoke.
        with tempfile.TemporaryDirectory() as folder:
            worker = _Worker("qwen", {"python": sys.executable}, folder, time.monotonic() + 10)
            try:
                response = worker.request({"op": "shell", "command": "anything"}, time.monotonic() + 10)
                self.assertEqual(response["status"], "error")
                self.assertIn("Unsupported Qwen request", response["error"]["message"])
            finally:
                worker.close()


class JinaSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        options = DEFAULTS["jina"]
        self.repositories = {
            "jinaai/jina-clip-v2": (options["revision"], [
                "config.json", "model.safetensors", "tokenizer.json", "preprocessor_config.json"]),
            "jinaai/jina-clip-implementation": (options["code_revision"], [
                "configuration_clip.py", "modeling_clip.py"]),
            "jinaai/jina-embeddings-v3": (options["text_config_revision"], ["config.json"]),
            "jinaai/xlm-roberta-flash-implementation": (options["text_code_revision"], [
                "configuration_xlm_roberta.py", "modeling_xlm_roberta.py"]),
        }
        self.calls = []
        for repository, (_, files) in self.repositories.items():
            folder = self.root / repository.split("/")[-1]
            folder.mkdir()
            for filename in files:
                (folder / filename).write_text("{}" if filename.endswith(".json") else "fixture")
        self.modules = {
            "huggingface_hub": SimpleNamespace(snapshot_download=self.download),
            "transformers": SimpleNamespace(AutoModel=object),
            "einops": SimpleNamespace(), "timm": SimpleNamespace(), "requests": SimpleNamespace(),
        }

    def download(self, repository, *, revision, local_files_only, allow_patterns=None, ignore_patterns=None):
        expected_revision, cached_files = self.repositories[repository]
        self.assertEqual(revision, expected_revision)
        self.assertTrue(local_files_only)
        self.calls.append((repository, allow_patterns, ignore_patterns))
        # The cached Hub tree knows these files exist remotely, but this runtime
        # deliberately has no ONNX, alternate weights or documentation downloaded.
        remote_files = cached_files + ["README.md", ".gitattributes", "onnx/model.onnx", "pytorch_model.bin"]
        requested = [name for name in remote_files
                     if (allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns))
                     and not any(fnmatch.fnmatch(name, p) for p in ignore_patterns or [])]
        folder = self.root / repository.split("/")[-1]
        missing = [name for name in requested if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError("Incomplete requested snapshot: " + ", ".join(missing))
        return str(folder)

    def check(self):
        with patch.dict(sys.modules, self.modules):
            adapter = JinaAdapter("jina", {})
            adapter._check()
            return adapter

    def test_prepared_four_snapshot_subset_is_sufficient_and_hashed(self):
        adapter = self.check()
        self.assertTrue(adapter.checked)
        self.assertEqual(len(self.calls), 4)
        resources = {Path(row["path"]) for row in adapter.provenance["resources"]}
        for repository, (_, files) in self.repositories.items():
            for filename in files:
                self.assertIn(self.root / repository.split("/")[-1] / filename, resources)
        self.assertFalse(adapter.provenance["downloads"])

    def test_missing_required_file_in_each_snapshot_is_still_rejected(self):
        for repository, (_, files) in self.repositories.items():
            for filename in files:
                path = self.root / repository.split("/")[-1] / filename
                original = path.read_bytes()
                with self.subTest(repository=repository, filename=filename):
                    path.unlink()
                    try:
                        with self.assertRaisesRegex(FileNotFoundError, "Incomplete requested snapshot"):
                            self.check()
                    finally:
                        path.write_bytes(original)

    def test_unfiltered_snapshot_contract_is_unchanged(self):
        with patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(FileNotFoundError, "onnx/model.onnx"):
                _snapshot("jinaai/jina-clip-v2", DEFAULTS["jina"]["revision"])
        self.assertEqual(self.calls[-1][1:], (None, None))


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires optional Transformers runtime")
class JinaLocalModuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = {
            "modeling_lora.py": "from .modeling_xlm import Base\nclass Model(Base):\n    pass\n",
            "modeling_xlm.py": "from .rotary import VALUE\nclass Base:\n    value = VALUE\n",
            "rotary.py": "VALUE = 17\n",
            "convert_weights.py": "import unrelated_conversion_dependency\n",
            "config.json": json.dumps({"auto_map": {"AutoModel": "pinned/repo--modeling_lora.Model"}}),
            "tokenizer.json": "{}", "tokenizer_config.json": "{}", "special_tokens_map.json": "{}",
        }
        for name, content in self.sources.items():
            (self.root / name).write_text(content)
        self.adapter = JinaAdapter("jina", {})
        self.adapter.text_code = self.adapter.text_snapshot = self.root
        self.adapter.snapshot = str(self.root)
        self.addCleanup(self.adapter.close)

    def test_recursive_local_imports_load_through_real_transformers(self):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        bundle = self.adapter._prepare_text_bundle()
        cls = get_class_from_dynamic_module("modeling_lora.Model", str(bundle), local_files_only=True)
        self.assertEqual(cls().value, 17)
        for name, content in self.sources.items():
            self.assertEqual((self.root / name).read_text(), content)
            if name != "config.json":
                self.assertEqual((bundle / name).read_text(), content)
        self.assertEqual(json.loads((bundle / "config.json").read_text())["auto_map"],
                         {"AutoModel": "modeling_lora.Model"})

    def test_missing_nested_source_is_rejected_before_loading(self):
        (self.root / "rotary.py").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "rotary.py"):
            self.adapter._prepare_text_bundle()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional Torch runtime")
    def test_cpu_construction_and_strict_checkpoint_failure_leave_no_loaded_model(self):
        import torch
        from safetensors.torch import save_file

        state = {"weight": torch.full((2, 3), 0.25), "bias": torch.ones(2)}

        def construct(config, **kwargs):
            self.assertEqual(kwargs["dtype"], torch.float32)
            self.assertEqual(torch.linspace(0, 1, 2)[-1].item(), 1.0)
            model = torch.nn.Linear(3, 2)
            model.encode_text = model.encode_image = lambda *args, **kwargs: None
            return model

        config = SimpleNamespace(text_config=SimpleNamespace())
        self.adapter.options["device"] = "cpu"
        self.adapter.checked = True
        self.adapter._begin()
        with (
            patch.object(self.adapter, "_prepare_text_bundle", return_value=self.root),
            patch("transformers.AutoConfig.from_pretrained", return_value=config),
            patch("transformers.AutoModel.from_config", side_effect=construct),
            patch("transformers.AutoModel.from_pretrained", side_effect=AssertionError("meta loading is unsafe")),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
            patch("transformers.AutoImageProcessor.from_pretrained", return_value=object()),
        ):
            save_file({"weight": state["weight"]}, self.root / "model.safetensors")
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                self.adapter._load()
            self.assertIsNone(self.adapter.model)
            save_file(state, self.root / "model.safetensors")
            self.adapter._load()
            for name, value in self.adapter.model.state_dict().items():
                self.assertTrue(torch.equal(value, state[name]))


if __name__ == "__main__":
    unittest.main()
