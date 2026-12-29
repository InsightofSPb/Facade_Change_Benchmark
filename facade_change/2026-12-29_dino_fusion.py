"""Fit the existing 13-parameter layer-map diagnostic on known real TRAIN pixels."""
from __future__ import annotations

import time

import numpy as np

from scripts.real_eval.robustness_run import _apply_head, _diagnostic_head, _head_parameter_sha256, _head_spec

from .alignment_session import artifact
from .history_features import digest, progress
from .io import read_json

MAPS = ("dinov2_block_2", "dinov2_block_5", "dinov2_block_8", "dinov2")
EPOCHS = 5
BATCH = 16


def predict(values, fit):
    """Apply the frozen pointwise head to the study's merged, valid pixel vectors."""
    state = fit["weights"]
    x = np.stack([values[k] for k in MAPS], axis=0).astype(np.float32, copy=False)
    for layer, width in (("hidden", 2), ("output", 1)):
        w = np.asarray(state[layer + ".weight"], np.float32).reshape(width, -1)
        b = np.asarray(state[layer + ".bias"], np.float32)
        x = w @ x + b[:, None]
        if layer == "hidden":
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-np.clip(x[0], -80, 80)))


class Head:
    def __init__(self, source, data, out, device, prior):
        import torch

        self.timing = {}
        self.source = source
        self.model = _diagnostic_head().to(device)
        hashes = source.metadata["settings"]["run_sha256"]
        path = f"method_contracts/{source.method}.json"
        splits = {row["split"] for row in data.cases}
        if prior is not None:
            if splits != {"test"}:
                raise ValueError("Frozen VAL contract requires TEST-only inputs")
            record = read_json(prior / "run.json")
            fit = read_json(artifact(prior, record, path, data.fp.files))["settings"]["fit"]
            if fit["epochs"] != EPOCHS or not fit["complete"]:
                raise ValueError("A smoke head cannot be used for TEST")
        else:
            if splits != {"train", "val"} or any(
                    r["branch"] != "real" or r["nuisance_kind"] != "identity" for r in data.cases):
                raise ValueError("dinov2_learned requires original TRAIN + VAL pairs")
            train = [r for r in data.cases if r["split"] == "train"]
            val = [r for r in data.cases if r["split"] == "val"]
            if {r["building_id"] for r in train} & {r["building_id"] for r in val}:
                raise ValueError("TRAIN and VAL buildings overlap")
            origin = dict(split="train", complete=data.selection["complete_requested_splits"],
                          run_sha256=hashes["dinov2"], training_ids=digest([r["case_id"] for r in train]))
            if (out / path).exists():
                fit = read_json(out / path)["settings"]["fit"]
                if any(fit[k] != v for k, v in origin.items()):
                    raise ValueError("Different TRAIN maps or selection since the interrupted run")
            else:
                fit = self.train(data, train, device, origin)
        if (fit["split"] != "train" or _head_parameter_sha256(fit["weights"]) != fit["parameter_sha256"]
                or fit["initial_sha256"] != _head_spec()["parameter_sha256"]):
            raise ValueError("Unexpected DINOv2 layer weights or fit provenance")
        self.model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in fit["weights"].items()})
        self.model.requires_grad_(False).eval()
        self.parameter_sha256 = fit["parameter_sha256"]
        self.metadata = dict(method=source.method, output_kind="score", device=device,
                             implementation_version="2026-12-29-dino-layers-v1",
                             settings=dict(inputs=list(MAPS), run_sha256=hashes, fit=fit,
                                           reduction=_head_spec()["architecture_version"]))

    def layers(self, case, support):
        with np.load(self.source.archive("b11", case), allow_pickle=False) as archive:
            arrays = [archive[k] for k in (*MAPS[:-1], "scores")]
        for x in arrays:
            if (x.shape != support.shape or x.dtype != np.float32 or not np.isnan(x[~support]).all()
                    or not np.isfinite(x[support]).all() or np.any((x[support] < 0) | (x[support] > 1))):
                raise ValueError(f"Invalid DINOv2 score map for {case['case_id']}")
        return arrays

    def train(self, data, rows, device, origin):
        import torch

        start_time = time.perf_counter()
        samples = []
        positives = known = 0
        for row in progress(rows, "DINOv2 · карты TRAIN"):
            _, _, support, target, _ = data.inputs(row)
            valid = support & (target != 255)
            if not valid.any():
                continue
            # 1x1 kernels have no spatial neighbourhood. Pack just the labelled pixels.
            scores = self.layers(row, support)
            pixels = np.stack([x[valid] for x in (*scores, target)])
            samples.append(torch.from_numpy(pixels.astype(np.float32, copy=False)))
            known += int(valid.sum())
            positives += int((target[valid] == 1).sum())
        self.timing["load_seconds"] = time.perf_counter() - start_time
        if not 0 < positives < known:
            raise ValueError("DINOv2 fusion requires both stable and changed pixels on TRAIN")
        pos_weight = (known - positives) / positives
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        rng = np.random.default_rng(42)
        losses = []
        epochs = EPOCHS if origin["complete"] else 1
        epoch_times = []
        for epoch in range(epochs):
            started = time.perf_counter()
            order = rng.permutation(len(samples))
            total = torch.zeros((), device=device)
            for start in progress(range(0, len(order), BATCH), f"DINOv2 · TRAIN {epoch + 1}/{epochs}"):
                batch = torch.cat([samples[i] for i in order[start:start + BATCH]], dim=1).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model.logits(batch[:4][None, :, None, :]).flatten()
                loss = criterion(logits, batch[4])
                loss.backward()
                optimizer.step()
                total += loss.detach() * logits.numel()
            losses.append(float(total.item() / known))
            epoch_times.append(time.perf_counter() - started)
            if not np.isfinite(losses[-1]):
                raise ValueError("Non-finite DINOv2 fusion loss")
        self.timing.update(epochs_seconds=epoch_times, batch_size=BATCH, full_epochs=EPOCHS)
        weights = {k: v.detach().cpu().tolist() for k, v in self.model.named_parameters()}
        return dict(origin, epochs=epochs, samples=len(samples), known_pixels=known, changed_pixels=positives,
                    loss="weighted BCE", pos_weight=pos_weight, loss_by_epoch=losses,
                    optimizer="Adam", learning_rate=0.01, batch_crops=BATCH, seed=42, weights=weights,
                    initial_sha256=_head_spec()["parameter_sha256"], parameter_sha256=_head_parameter_sha256(weights))

    def score_case(self, case, support):
        return _apply_head(self.layers(case, support), support, self.model, self.parameter_sha256)
