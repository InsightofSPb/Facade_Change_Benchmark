"""Measure the Seg queue in wall seconds. Separate one-time loads, epochs and native images."""
from __future__ import annotations

import importlib
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean

from .io import read_json, sha256, write_json

clock = importlib.import_module(".2026-12-28_training_time", __package__)
TIMING = "2026-12-29-seg-time.json"


def fit_projection(history, size, epochs, samples, wall):
    """Expand only the measured loops. TRAIN evaluation is every fourth epoch, VAL every epoch."""
    train = sum(h["train_seconds"] for h in history)
    val = sum(h["evaluation_seconds"]["val"] for h in history)
    extra = sum(h["evaluation_seconds"].get("train", 0) for h in history)
    count = len(history)
    if samples:
        train *= (size["train_originals"] + size["train_augmented"]) / samples
        val *= size["val_originals"] / min(clock.LIMITS["val"], size["val_originals"])
        extra *= size["train_originals"] / min(clock.LIMITS["train"], size["train_originals"])
    scheduled = sum(h["train_evaluated"] for h in history)
    startup = max(0., wall - sum(h["seconds"] for h in history))
    # Until the first scheduled TRAIN pass use the measured VAL rate on original crops.
    train_eval = extra / scheduled if scheduled else val / count * size["train_originals"] / size["val_originals"]
    return startup + (train + val) * epochs / count + train_eval * len(epochs_for_train(epochs))


def epochs_for_train(epochs):
    # The trainer lives in a separate worker. Do not import its torch dependency in the coordinator.
    from math import ceil
    return sorted(set(range(ceil(.2 * epochs), epochs + 1, ceil(.2 * epochs))) | {epochs})


def image_projection(walls, total, startup=0.):
    """A retained worker is loaded once. SAM3 chains include their per-image launches."""
    startup = min(walls[0], max(0., startup))
    return startup + (sum(walls) - startup) * total / len(walls)


class Timer:
    epochs = 20

    def __init__(self, out, signature, jobs, estimate, size, started):
        self.started, self.out, self.size = started, out, size
        self.signature, self.estimate = signature, estimate
        self.jobs = {k: dict(status="pending") for k in jobs}
        self.reference = None
        if not estimate:
            for path in sorted(out.parent.glob("*-estimate/" + TIMING), reverse=True):
                try:
                    record = read_json(path.parent / "run.json")
                    if record["status"] != "completed" or record["artifact_sha256"][TIMING] != sha256(path):
                        continue
                    saved = read_json(path)
                    if saved["signature"] != signature or set(saved["jobs"]) != set(jobs):
                        continue
                    for key, row in self.jobs.items():
                        row["projected_seconds"] = saved["jobs"][key]["projected_seconds"]
                    self.reference = str(path)
                    print("Источник прогноза ·", path, flush=True)
                    break
                except (KeyError, OSError, ValueError):
                    continue
        self.save("Начало")

    def save(self, label=None):
        elapsed = time.monotonic() - self.started
        seconds, missing = 0., []
        for key, job in self.jobs.items():
            if not self.estimate and job["status"] in ("completed", "reused"):
                continue
            if job.get("projected_seconds") is None or job["status"] == "failed":
                missing.append(key)
            else:
                spent = 0 if self.estimate else job.get("seconds", 0)
                seconds += max(0., job["projected_seconds"] - spent)
        # Charge setup once, outside the per-stage projections.
        if self.estimate:
            seconds += max(0., elapsed - sum(r.get("seconds", 0) for r in self.jobs.values()))
        free = shutil.disk_usage(self.out).free / 2**30
        result = dict(signature=self.signature, estimate_from=self.reference, timing_sample=self.estimate,
                      elapsed_seconds=elapsed, free_gib=free, unknown=missing, jobs=self.jobs,
                      covered_seconds=seconds, estimated_full_seconds=seconds if self.estimate and not missing else None,
                      eta_seconds=seconds if not self.estimate and not missing else None)
        write_json(self.out / TIMING, result)
        if label:
            text = ("полный прогон" if self.estimate else "осталось") + f" ~{clock.duration(seconds)}"
            if missing:
                text = f"ожидают замера {len(missing)}/{len(self.jobs)}"
                if len(missing) < len(self.jobs):
                    text += f" · по известным ~{clock.duration(seconds)}"
            print(f"{label} · прошло {clock.duration(elapsed)} · {text} · свободно {free:.1f} ГиБ", flush=True)
        return result

    def start_fit(self, name):
        self.jobs["train/" + name].update(status="running")
        self.save()

    def train(self, name, folder, cmd):
        """Read only atomically published history. Never leave a worker running after cancellation."""
        started = time.monotonic()
        job = self.jobs["train/" + name]
        proc = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1])
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if self.estimate or not (folder / "history.json").is_file():
                        continue
                    history = read_json(folder / "history.json")
                    if not history or len(history) == job.get("epochs_done"):
                        continue
                    wall = time.monotonic() - started
                    projected = fit_projection(history, self.size, self.epochs, None, wall)
                    samples = read_json(folder / "config.json")["training_samples"]
                    job.update(seconds=wall, epochs_done=len(history), projected_seconds=projected,
                               crops_per_second=samples / mean(h["train_seconds"] for h in history))
                    self.save(f"{name} · эпоха {len(history)}/{self.epochs} · до конца модели "
                              f"~{clock.duration(max(0., projected - wall))}")
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def finish_fit(self, name, fit):
        job = self.jobs["train/" + name]
        wall = fit["seconds"]
        job.update(seconds=wall, projected_seconds=wall)
        if fit.get("reason"):
            job.update(status="failed", reason=fit["reason"])
        elif fit["reused"]:
            job.update(status="reused")
        else:
            folder = Path(fit["training_run"])
            history = read_json(folder / "history.json")
            samples = fit["train_samples"]
            job.update(status="completed", epochs_done=len(history), train_samples=samples,
                       crops_per_second=samples / mean(h["train_seconds"] for h in history),
                       peak_memory_bytes=read_json(folder / "summary.json").get("peak_cuda_allocated_bytes"))
            if self.estimate:
                job["projected_seconds"] = fit_projection(history, self.size, self.epochs, samples, wall)
        self.save(f"{name} · {job['status']} · {clock.duration(wall)} · "
                  f"на весь TRAIN/VAL ~{clock.duration(job['projected_seconds'])}")
