"""Facade adaptation of the author's two-cross-attention RSCD head."""
from __future__ import annotations

import importlib
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .alignment_session import artifact
from .io import finish_record, new_directory, read_json, run_record, sha256, write_json
from .methods.rscd import build_rscd
from .segmentation.train import gpu_preflight

checkpoints = importlib.import_module(".2026-10-04_msdzip_h0", __package__)


def samples(crops, targets, timing_sample=False):
    """Both initializations use exactly the same precomputed views and labels."""
    run = read_json(targets / "run.json")
    if (run.get("kind") != "shared_cd_augmentations" or run.get("status") != "completed"
            or run["config"]["input_sha256"]["crops"] != sha256(crops / "run.json")):
        raise ValueError("RSCD needs the shared TRAIN/VAL pairs from this crop export")
    index = read_json(artifact(targets, run, "index.json", {}))
    summary = read_json(artifact(targets, run, "summary.json", {}))
    if index["split"] != read_json(crops / "split.json"):
        raise ValueError("RSCD split differs from the reviewed crop split")
    rows = {"train": [], "val": []}
    counts = np.zeros(2, dtype=np.int64)
    cases = index["cases"]
    if timing_sample:
        clock = importlib.import_module(".2026-12-28_training_time", __package__)
        cases = clock.timing_sample(cases, "base_id")
    for case in tqdm(cases, desc="RSCD · RGB и маски", unit="пар"):
        part = case["split"]
        if (part not in rows or index["split"]["building_assignments"][case["building_id"]] != part
                or (part == "val" and case["variant"])):
            raise ValueError("Invalid split or augmented VAL pair")
        with np.load(artifact(targets, run, case["path"], {}), allow_pickle=False) as arrays:
            target = arrays["target"]
            known = target != 255
            if not known.any():
                continue
            if target.shape != (224, 224):
                raise ValueError("RSCD Facade expects 224×224 crop pairs")
            if part == "train":
                counts += np.bincount(target[known], minlength=2)
            rows[part].append((arrays["before"], arrays["after"], target, case["building_id"]))
    if not counts.all() or not rows["val"]:
        raise ValueError("RSCD needs both classes on TRAIN and known VAL pixels")
    return rows, counts.tolist(), summary["original_coverage"]


def batch(items, device):
    before, after, labels, buildings = zip(*items)
    x = torch.from_numpy(np.stack((before, after))).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(np.stack(labels)).to(device=device, dtype=torch.long)
    return x.permute(0, 1, 4, 2, 3) / 255., y, buildings


def run_epoch(model, rows, weight, device, batch_size, epoch, epochs, optimizer=None, seed=42):
    training = optimizer is not None
    model.train(training)
    model.backbone.eval()
    rng = np.random.default_rng(seed + epoch) if training else None
    order = rng.permutation(len(rows)) if training else range(len(rows))
    by_building = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    phase = "TRAIN" if training else "VAL"
    summed_loss = denominator = 0.
    started = time.monotonic()
    with torch.set_grad_enabled(training), tqdm(
            total=len(rows), desc=f"RSCD {phase} {epoch}/{epochs}", unit="пар") as bar:
        for i in range(0, len(rows), batch_size):
            items = [rows[j] for j in order[i:i + batch_size]]
            rgb, y, buildings = batch(items, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(rgb[0], rgb[1])
            if logits.shape != (*y.shape, 2) or not torch.isfinite(logits).all():
                raise ValueError("Invalid RSCD output")
            # Mean over valid pixels with inverse TRAIN-frequency weights.
            loss_sum = F.cross_entropy(logits.movedim(-1, 1), y, weight=weight,
                                       ignore_index=255, reduction="sum")
            norm = (y == 0).sum() * weight[0] + (y == 1).sum() * weight[1]
            loss = loss_sum / norm
            if not torch.isfinite(loss):
                raise ValueError("Non-finite RSCD loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                changed = logits.argmax(dim=-1).bool()
                counts = torch.stack([changed & (y == 1), changed & (y == 0),
                                      ~changed & (y == 1)], dim=-1).sum(dim=(1, 2))
                for key, values in zip(buildings, counts.cpu().numpy()):
                    by_building[key] += values
            summed_loss += loss_sum.detach().item()
            denominator += norm.item()
            bar.set_postfix(loss=f"{summed_loss / denominator:.4f}", refresh=False)
            bar.update(len(items))
    scores = [2 * tp / (2 * tp + fp + fn) for tp, fp, fn in by_building.values() if tp + fp + fn]
    if not training and not scores:
        raise ValueError("No defined building-level VAL F1 for RSCD")
    return summed_loss / denominator, float(np.mean(scores)) if scores else None, time.monotonic() - started


def train(crops, targets, out, options, *, transfer, device, epochs=10, batch_size=4,
          learning_rate=4e-5, seed=42, on_epoch=None, timing_sample=False):
    """Only TRAIN changes weights. VAL selects the epoch at fixed argmax."""
    out, crops, targets = Path(out), Path(crops), Path(targets)
    gpu = gpu_preflight(device)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    wrapped, utils, info = build_rscd(options, load_head=transfer)
    model = wrapped.module.to(device)
    model.upsample.size = (224, 224)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("RSCD must have a frozen DINO backbone and a trainable head")
    rows, counts, coverage = samples(crops, targets, timing_sample)
    config = dict(initialization="PSCD" if transfer else "random", model=info,
                  crops_sha256=sha256(crops / "run.json"), pairs_sha256=sha256(targets / "run.json"),
                  split_sha256=sha256(crops / "split.json"), seed=seed, epochs=epochs, device=str(device),
                  batch_size=batch_size, learning_rate=learning_rate, optimizer="Adam",
                  train_pixel_counts=counts, loss="TRAIN inverse-frequency cross entropy, ignore 255",
                  selection="VAL mean of defined building F1 at argmax, earliest tie",
                  target="annotation-derived change", source_sha256=sha256(__file__))
    if timing_sample:
        config["timing_sample"] = {part: len(items) for part, items in rows.items()}
    weight = torch.tensor(counts[::-1], device=device, dtype=torch.float32)
    weight /= weight.sum()
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    last = out / "last.pth"
    best = out / "best.pth"
    history, winner = [], None
    record = run_record("rscd_facade_training", config)
    if out.exists():
        expected = record["config_sha256"]
        record = read_json(out / "run.json")
        if (record.get("kind") != "rscd_facade_training" or record["config_sha256"] != expected
                or record["status"] not in {"running", "interrupted", "failed"}):
            raise ValueError(f"Incompatible or completed RSCD output · {out}")
        if last.is_file():
            saved = torch.load(last, map_location="cpu", weights_only=True)
            if saved["config_sha256"] != record["config_sha256"]:
                raise ValueError("RSCD resume configuration changed")
            _, unused = utils.load_grad_required_state(wrapped, saved["model"], verbose=False, return_details=True)
            if unused:
                raise ValueError("Unexpected RSCD resume keys")
            optimizer.load_state_dict(saved["optimizer"])
            history, winner = saved["history"], saved["winner"]
            checkpoints._restore_rng(saved["rng"], torch.device(device))
            print(f"RSCD · продолжаю после эпохи {len(history)}", flush=True)
    else:
        new_directory(out)
    record.pop("error", None)
    record.update(status="running", gpu_preflight=gpu, coverage=coverage)
    write_json(out / "run.json", record)

    def state():
        return {name: tensor.detach().cpu().clone()
                for name, tensor in utils.get_grad_required_state(wrapped).items()}

    try:
        for epoch in range(len(history) + 1, epochs + 1):
            t0 = time.monotonic()
            loss, _, seconds = run_epoch(model, rows["train"], weight, device, batch_size,
                                         epoch, epochs, optimizer, seed)
            val_loss, score, val_time = run_epoch(model, rows["val"], weight, device, batch_size, epoch, epochs)
            if winner is None or score > winner["val_f1"]:
                winner = dict(model=state(), args={"model": info["checkpoint_model_args"]},
                              epoch=epoch, val_f1=score, initialization=config["initialization"],
                              config_sha256=record["config_sha256"])
            history.append(dict(epoch=epoch, train_loss=loss, val_loss=val_loss, val_f1=score,
                                train_seconds=seconds, val_seconds=val_time, seconds=time.monotonic() - t0))
            checkpoints._atomic_torch_save(last, dict(
                model=state(), optimizer=optimizer.state_dict(), winner=winner, history=history,
                config_sha256=record["config_sha256"], rng=checkpoints._rng_state(torch.device(device))))
            write_json(out / "history.json", history)
            print(f"RSCD · VAL F1 {score:.4f} · лучшая эпоха {winner['epoch']}", flush=True)
            if on_epoch:
                on_epoch(history, len(rows["train"]))
        checkpoints._atomic_torch_save(best, winner)
        summary = dict(best_epoch=winner["epoch"], best_val_f1=winner["val_f1"], test_evaluated=False,
                       initialization=config["initialization"], checkpoint_sha256=sha256(best),
                       train_pairs=len(rows["train"]), val_pairs=len(rows["val"]))
        write_json(out / "summary.json", summary)
        finish_record(out, record, "completed_exploratory")
        return summary
    except BaseException as exc:
        finish_record(out, record, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc))
        raise
