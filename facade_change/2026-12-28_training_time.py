"""Per-model rate, epoch timing and remaining wall time for the CD queue."""
from __future__ import annotations

import csv
import time
from statistics import mean

from .io import read_json, write_json

REPORT = "2026-12-28-timing"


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
            left = 0 if row["status"] == "completed" else row["epochs"] - row["epochs_completed"]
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
