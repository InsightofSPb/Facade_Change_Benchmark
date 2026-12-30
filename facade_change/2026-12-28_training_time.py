"""Per-model rate, epoch timing and remaining wall time for the CD queue."""
from __future__ import annotations

import csv
import time
from statistics import mean

from .io import read_json, write_json

REPORT = "2026-12-28-timing"
LIMITS = {"train": 64, "val": 32}


def timing_sample(rows, key, *, both_labels=False):
    """Select whole crop families by stable ID, regardless of iteration order."""
    from .history_features import digest

    chosen = set()
    for part, limit in LIMITS.items():
        subset = [r for r in rows if r["split"] == part]
        ids = sorted({r[key] for r in subset}, key=lambda value: digest([42, value]))
        if both_labels:
            # Classifier calibration requires a real negative even in very skewed data.
            labels = {row[key]: str(row["label"]) for row in subset}
            first = {next((i for i in ids if labels[i] == label), None) for label in ("0", "1")}
            ids.sort(key=lambda i: i not in first)
        chosen.update((part, value) for value in ids[:limit])
    return [r for r in rows if (r["split"], r[key]) in chosen]


def duration(seconds):
    if seconds is None:
        return "—"
    hours, seconds = divmod(round(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def measure(device, model, forward, train_steps, val_steps):
    """Time synthetic forward/backward passes on a disposable model, without updates."""
    import torch

    def phase(training):
        model.train(training)
        if hasattr(model, "backbone"):
            model.backbone.eval()
        with torch.set_grad_enabled(training):
            for i in range(5):
                if i == 2:
                    torch.cuda.synchronize(device)
                    start = time.perf_counter()
                model.zero_grad(set_to_none=True)
                output = forward(model)
                if not torch.isfinite(output).all():
                    raise ValueError("Non-finite output during GPU timing")
                if training:
                    output.float().square().mean().backward()
            torch.cuda.synchronize(device)
        return (time.perf_counter() - start) / 3

    return train_steps * phase(True) + val_steps * phase(False)


def curve(values, color):
    low, high = min(values), max(values)
    points = " ".join(f"{5 + i * 290 / max(1, len(values) - 1):.2f},"
                      f"{72 - 64 * (v - low) / (high - low) if high > low else 40:.2f}"
                      for i, v in enumerate(values))
    x, y = points.split()[-1].split(",")
    return (f'<svg width="300" height="80" viewBox="0 0 300 80"><polyline points="{points}" '
            f'fill="none" stroke="{color}" stroke-width="3"/>'
            f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/></svg>'
            f'<br>{values[0]:.4f} → {values[-1]:.4f} · min {low:.4f} · max {high:.4f}')


class Timing:
    def __init__(self, folder, jobs, device):
        self.folder, self.jobs, self.device = folder, jobs, device
        self.path = folder / (REPORT + ".json")
        self.data = read_json(self.path) if self.path.is_file() else {"device": device, "models": {}}
        self.rows = self.data["models"]
        for name, spec in jobs.items():
            self.rows.setdefault(name, dict(model=name, status="pending", epochs=spec["epochs"],
                                             metric=spec["metric"], unit=spec["unit"], history=[]))

    def epoch(self, name, history, size):
        import torch

        if not history:
            return
        row = self.rows[name]
        metric = row["metric"]
        row["history"] = [
            dict(epoch=h["epoch"], train_loss=h.get("train_bpb", h.get("optimizer_loss", h.get("train_loss"))),
                 val_score=h[metric], train_seconds=h["train_seconds"],
                 train_eval_seconds=h.get("evaluation_seconds", {}).get("train", 0),
                 val_seconds=h.get("val_seconds", h.get("evaluation_seconds", {}).get("val", 0)),
                 seconds=h.get("seconds", h["train_seconds"] + h.get("val_seconds", 0)))
            for h in history]
        row.update(status="running", train_size=size,
                   peak_gib=max(row.get("peak_gib", 0), torch.cuda.max_memory_allocated(self.device) / 2**30))
        self.save()
        print(f"{name} · {len(history)}/{row['epochs']} · {row['train_per_second']:.1f} {row['unit']}/с "
              f"· {row['peak_gib']:.2f} GiB · эпоха {duration(row['history'][-1]['seconds'])} "
              f"· осталось модели ~{duration(row['eta_seconds'])} · очереди ~{duration(self.data['eta_seconds'])}",
              flush=True)

    def save(self):
        for row in self.rows.values():
            entries = row["history"]
            if entries:
                row["epoch_seconds"] = mean(h["seconds"] for h in entries)
                row["train_per_second"] = row["train_size"] / max(1e-9, mean(h["train_seconds"] for h in entries))
                row["elapsed_epochs_seconds"] = sum(h["seconds"] for h in entries)
            row["epochs_completed"] = len(entries)
        for name, row in self.rows.items():
            peer = self.rows[self.jobs[name].get("peer", name)]
            estimate = row.get("epoch_seconds", peer.get("epoch_seconds", row.get("probe_epoch_seconds")))
            row["estimated_epoch_seconds"] = estimate
            left = 0 if row["status"] in {"completed", "deferred", "failed"} else row["epochs"] - row["epochs_completed"]
            row["eta_seconds"] = 0 if not left else None if estimate is None else left * estimate
        remaining = [row["eta_seconds"] for row in self.rows.values()]
        self.data["eta_seconds"] = None if None in remaining else sum(remaining)
        write_json(self.path, self.data)
        fields = ("model", "status", "epochs", "epochs_completed", "train_size", "unit", "train_per_second", "peak_gib",
                  "probe_epoch_seconds", "epoch_seconds", "elapsed_epochs_seconds", "eta_seconds",
                  "metric", "best_epoch", "best_value", "inference_seconds_per_pair", "checkpoint")
        with self.path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows.values())
        html = ['<!doctype html><meta charset="utf-8"><title>Обучение CD</title>',
                '<style>body{font:15px system-ui;margin:3vw;color:#17374a}td,th{padding:14px;'
                'text-align:left;border-bottom:1px solid #ccc}table{border-collapse:collapse}</style>',
                '<h1>Обучение CD</h1><p>По горизонтали — эпохи. У каждого графика свой диапазон.</p>',
                '<table><tr><th>Модель<th>TRAIN · loss<th>VAL · метрика выбора<th>Лучшая эпоха']
        for name, row in self.rows.items():
            if not row["history"]:
                continue
            loss = [h["train_loss"] for h in row["history"]]
            score = [h["val_score"] for h in row["history"]]
            best = min(score) if row["metric"] == "val_bpb" else max(score)
            html.append(f"<tr><td>{name}<br>{len(score)}/{row['epochs']} · {row['status']}"
                        f"<td>{curve(loss, '#16776d')}<td>{row['metric']}<br>{curve(score, '#344fba')}"
                        f"<td>{score.index(best) + 1} · {best:.4f}</tr>")
        self.path.with_suffix(".html").write_text("\n".join(html) + "</table>", encoding="utf-8")

    def show(self):
        self.save()
        print("\nМодель                    Статус         Эпоха    Осталось    Скорость TRAIN")
        for row in self.rows.values():
            speed = f"{row['train_per_second']:.1f} {row['unit']}/с" if "train_per_second" in row else "—"
            print(f"{row['model']:25} {row['status']:11} "
                  f"{duration(row['estimated_epoch_seconds'])}   "
                  f"{duration(row['eta_seconds'])}    {speed}")
        print(f"Осталось очереди ~{duration(self.data['eta_seconds'])} · чч:мм:сс", flush=True)


def base_epoch_projection(folder, base):
    """Expand actual optimizer and evaluation loops, charging setup just once."""
    from .segmentation.train import train_evaluation_epochs

    config = read_json(folder / base.CONFIG)
    shared = folder.parents[2] / "training/shared"
    pairs = read_json(shared / "pairs/summary.json")["rscd_pairs"]
    aug = read_json(shared / "augmentations/summary.json")
    timing = read_json(folder / (REPORT + ".json"))
    total, models = sum(timing["wall_seconds"].values()), {}
    for name in config["jobs"]:
        spec = base.JOBS[name]
        row = timing["models"][name]
        epoch, count = row["history"][0], spec["epochs"]
        scheduled, train_eval = 0, 0
        if name in base.DINO:
            run = read_json(folder / name / "run.json")["config"]
            scheduled = len(train_evaluation_epochs(count, run["train_eval_fraction"]))
            scale = aug["train_originals"] / min(aug["train_originals"], LIMITS["train"])
            train_eval = epoch["train_eval_seconds"] * scale
            full_train, full_val = aug["train_originals"] + aug["train_augmented"], aug["val_originals"]
            val_size = min(full_val, LIMITS["val"])
        elif name in base.RSCD:
            full_train, full_val = pairs["train"], pairs["val"]
            val_size = read_json(folder / name / "run.json")["config"]["timing_sample"]["val"]
        else:
            full_train, full_val = base.TRAIN_BYTES, base.VAL_BYTES
            val_size = config["msdzip_bytes"][1]
        seconds = (epoch["train_seconds"] * full_train / row["train_size"]
                   + epoch["val_seconds"] * full_val / val_size)
        projected = seconds * count + train_eval * scheduled
        models[name] = dict(sample_epoch_seconds=epoch["seconds"], sample_train=row["train_size"],
                            full_train=full_train, epochs=count, total_epoch_seconds=projected)
        total += projected - epoch["seconds"]
    return total, total, models


def history_epoch_projection(folder, wall, full, sampled, count, patience, expected):
    """Compare earliest possible stopping with the configured epoch limit."""
    import json

    from math import ceil

    batch = read_json(folder / "run.json")["config"]["batch_size"] if folder.name == "classifiers" else 1
    ratios = {p: ceil(full[p] / batch) / ceil(sampled[p] / batch) for p in LIMITS}
    seconds, projections = {}, {}
    with (folder / "events.jsonl").open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            if event["event_type"] in ("epoch_completed", "spatial_epoch"):
                seconds[event["model"]] = event["seconds"]
                projections[event["model"]] = (event["seconds"] + event["train_seconds"] * (ratios["train"] - 1)
                                               + event["val_seconds"] * (ratios["val"] - 1))
    if len(seconds) != expected:
        raise ValueError(f"{folder.name} · есть замеры только {len(seconds)}/{expected} моделей")
    per_epoch = sum(seconds.values())
    overhead = max(0, wall - per_epoch)
    projected = sum(projections.values())
    return (overhead + (patience + 1) * projected, overhead + count * projected,
            dict(sample_epoch_seconds=seconds, full_epoch_seconds=projections, full_events=full, sampled_events=sampled,
                 early_stop_epoch=patience + 1, max_epochs=count))


def pair_projection(summary, name, wall, sampled, full):
    """VAL is scored in calibration and read from cache in evaluation."""
    times = summary["case_seconds"][name]
    train, val = (times["evaluation"][part] for part in ("train", "val"))
    validation, calibration = summary["inputs_seconds"], times["calibration"]
    fixed = max(0, wall - validation - calibration - train - val)
    total = sum(full.values())
    estimate = (fixed + validation * total / sum(sampled.values())
                + (val + calibration) * full["val"] / sampled["val"]
                + train * (total - full["val"]) / sampled["train"])
    return estimate, estimate, dict(fixed_seconds=fixed, per_train_pair=train / sampled["train"],
                                    per_val_pair=(val + calibration) / sampled["val"])


def map_projection(folder, wall, scale):
    report = read_json(folder / "timing.json")
    if report["unmeasured"]:
        raise ValueError("Нет замеров " + ", ".join(report["unmeasured"]))
    startup = report["startup_seconds"]
    overhead = max(0, wall - startup - report["measured_scoring_seconds"])
    # The unprofiled portion includes both fixed work and per-event I/O and metrics.
    return (startup + overhead + report["estimated_hours_low"] * 3600,
            startup + overhead * scale + report["estimated_hours_high"] * 3600,
            dict(scoring=report["methods"], projected_map_bytes=report["projected_full_artifact_bytes_without_cache_savings"]))


def fusion_projection(folder, wall, events, observations):
    summary = read_json(next(folder.glob("*_summary.json")))
    context, maps = summary["context_seconds"], summary["maps_seconds"]
    setup_and_fit = max(0, wall - context - maps)
    estimate = setup_and_fit + context * observations + maps * events
    return estimate, estimate, dict(variants=summary["variants"], maps_seconds=maps, context_seconds=context)

