"""Comparable last-transition CD, strictly separated from anchor-pair metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import importlib
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

from . import crop_benchmark as benchmark
from .history_features import cache_lock
from .io import read_json, sha256, write_json

cd = importlib.import_module(".2026-12-28_cd_all", __package__)
inputs = importlib.import_module(".2026-12-29_cd_interventions", __package__)
maps = importlib.import_module(".2026-12-29_cd_maps", __package__)
report = importlib.import_module(".2026-12-29_cd_report", __package__)
diagnostics = importlib.import_module(".2026-12-29_cd_diagnostics", __package__)
fusion = importlib.import_module("data_analysis.2026-11-06_history_fusion")
metrics = cd.canonical.metrics
spatial = inputs.spatial
STUDY = "2026-12-29-study"
SELECTION = "2026-12-29-selection.json"
REQUEST = "2026-12-29-request.json"
NATIVE = {"anychange", "gescf"}
MEASURES = ("f1", "recall", "fpr", "ap_binned", "alarm")


def data_for(folder, part):
    return spatial.data_module.SpatialData(cd.gate.feature_dir(folder), folder / "labels", (part,))


def reuse_index(base, plan, jobs):
    # The worker rechecks exact ordered RGB and support bytes against PairCache.
    folder = plan["stages"].get("history")
    if not folder:
        return {}
    root = base / folder
    index = read_json(root / "maps_index.json")
    prepared = read_json(base / "prepared/index.json")
    tracks = {r["track_id"]: r for r in prepared["tracks"]}
    matching = {}
    for row in prepared["events"]:
        track = tracks[row["track_id"]]
        previous, current = track["observations"][row["frame"] - 1:row["frame"] + 1]
        key = (track["track_id"], previous["image_sha256"], current["image_sha256"])
        matching[key] = row["event_id"]
    result = {}
    for method, variants in index.items():
        if method in {"dinov2", "semantic_dino"}:
            continue
        units = {}
        for job in jobs:
            if job["condition"] != "clean" or job["trial"] == "H0":
                continue
            key = matching.get((job["track"], *job["images"]))
            if key is not None:
                units[job["unit_id"]] = variants["previous"][key]["unit_id"]
        result[method] = dict(root=str(root), units=units)
    return result


def launch(name, path):
    if name in cd.ALIGNED_METHODS:
        python = cd.extensions.python(cd, name)
    elif name in cd.compression.CODECS:
        python = cd.choose_python([sys.executable, *cd.workers()], "import openzl.ext, numpy, cv2, tqdm, PIL")
    elif name.startswith("zstd"):
        python = cd.choose_python([sys.executable, *cd.workers()], "import zstandard, numpy, cv2, tqdm, PIL")
    elif name == "spatial":
        python = cd.choose_python([*cd.workers(), sys.executable], "import torch, numpy, tqdm, cv2, PIL")
    else:
        python = sys.executable
    subprocess.run([python, "-s", "-B", "-u", "-m", maps.__name__, str(path), name],
                   cwd=cd.REPO, check=True)


def build_stage(folder, mode, study, rows, models, networks, context):
    path = folder / REQUEST
    identity = dict(split=study.part, mode=mode, lock=study.lock, events=[r["event_id"] for r in rows],
                    code=[sha256(m.__file__) for m in (inputs, maps, fusion, metrics)] + [sha256(__file__)])
    store = maps.Store(folder / "inputs", identity, resume=(folder / "inputs").exists())
    try:
        jobs = inputs.prepare(study.data, rows, mode, store)
        lookup = {r["event_id"]: r["track_id"] for r in rows}
        for job in jobs:
            job["track"] = lookup[job["event_id"]]
        store.finish("completed", count=len(jobs))
    finally:
        store.close()
    pending = [j for j in jobs if mode != "robust" or j["condition"] != "clean" or j["trial"] == "H0"]
    history = {}
    if "anomalydino_history" in models:
        root = study.data.history.history_root
        for row in rows:
            history[row["event_id"]] = [
                dict(id=o["observation_id"], sha256=o["rgb_sha256"], rgb=str(root / o["rgb"]),
                     support=str(root / o["support"])) for o in row["observations"][:-2]
            ]
    cfg = dict(identity=identity, jobs=pending, past=history, part=study.part, source=str(study.source),
               inputs=str(study.data_path), shared=str(study.shared), dev=str(study.dev),
               categories=study.data.categories, networks=networks, context=context,
               spatial_cache=str(study.base / "spatial-eval"),
               reuse=reuse_index(study.base, study.plan, pending) if mode == "selection" else {})
    cd.write_settings(path, cfg)
    complete = []
    for name in [*models, *(["spatial"] if networks else [])]:
        rec = folder / name / "run.json"
        try:
            if not rec.is_file() or read_json(rec)["status"] != "completed":
                launch(name, path)
            meta = read_json(rec)
            if meta["status"] != "completed" or read_json(rec.parent / "request.json")["request"] != sha256(path):
                raise ValueError(f"Другая выборка · {rec}")
            calls = meta["calls"]
            study.costs.append(dict(stage=folder.name, method=name if name != "spatial" else "+".join(networks),
                                    load_s=meta["load_seconds"], calls=calls, hit=meta["hits"], resumed=meta["resumed"],
                                    seconds=meta["inference_seconds"], peak_gib=meta["peak_gib"],
                                    s_per_event=meta["inference_seconds"] / calls if calls else None))
            complete.append(name)
        except (ValueError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
            if mode != "selection" or study.part == "test":
                raise
            detail = read_json(rec).get("error") if rec.is_file() else str(exc)
            study.notes.append(f"{name} · пропущен незавершённый метод · {detail}")
    return jobs, complete


class Study:
    def __init__(self, source, plan, base, test):
        self.plan, self.source, self.base = plan, source, base
        self.part = "test" if test else "val"
        self.dev = source / "cd" / cd.gate.DEV
        self.shared = Path(plan["shared"])
        self.data_path = base if test else self.shared
        self.lock = sha256(self.dev / cd.gate.LOCK)
        self.root = base / STUDY
        self.costs, self.notes = [], [f"Не завершено · {k}" for k in plan.get("incomplete", [])]
        self.data = data_for(self.data_path, self.part)
        self.rows, self.coverage = inputs.select(self.data, 0)
        self.by_id = {r["event_id"]: r for r in self.rows}
        self.spatial = []
        if "spatial" in plan["stages"]:
            bundle = read_json(self.shared / "spatial/models.json")
            self.spatial = [r["name"] for r in bundle["models"] if r["name"] in spatial.MODES]
        self.fusions, self.rules, self.native = {}, {}, set(NATIVE)
        key = plan["stages"].get("fusion")
        if key:
            state = read_json(self.dev / key / cd.gate.FUSION)
            self.parents = state["methods"]
            self.norm = {k: np.array(a) for k, a in state["normalizer"].items()}
            self.groups = state["groups"]
            self.models = {k: {p: np.array(a) for p, a in v.items()} for k, v in state["models"].items()}
            for spec in state["variants"]:
                if spec["mode"] == "previous" and spec["kind"] != "single":
                    self.rules[spec["method"]] = spec
                    self.fusions[spec["method"]] = [self.parents[i] for i in spec["columns"]]
                    if spec["native"]:
                        self.native.add(spec["method"])
        for name, members in cd.compression.FUSIONS.items():
            if name in plan["methods"]:
                self.fusions[name] = list(members)
        if cd.compression.LEARNED in self.fusions:
            name = cd.compression.LEARNED
            self.fusions[name] = list(benchmark.learned.MAPS)
            contract = self.dev / "methods" / name / "method_contracts" / (name + ".json")
            self.layer_fit = read_json(contract)["settings"]["fit"]
        self.family = {key: "dinov2" for key in benchmark.LAYER_MAPS}
        self.family["dinov2_b_reg"] = "dinomaly2_b"
        self.thresholds = {}
        self.fusion_time = Counter()
        self.fusion_events = Counter()

    def candidates(self, done):
        result = {}
        for name in done:
            if name != "spatial":
                result[name] = "history" if name == "anomalydino_history" else "single"
        if "dinov2" in done:
            for name in benchmark.LAYER_MAPS:
                if name != "dinov2_head":
                    result[name] = "single" if "_block_" in name else "fusion"
            if not any(n.startswith("dinov2_head") for n in self.notes):
                self.notes.append("dinov2_head · диагностическая голова исключена из рейтинга")
        if "dinomaly2_b" in done:
            result["dinov2_b_reg"] = "single"
        for name, members in self.fusions.items():
            if set(members) <= set(result):
                result[name] = "fusion"
        if "spatial" in done:
            for name in self.spatial:
                result[name] = "history" if name in {"convgru", "mean"} else "control"
        return result

    def sources(self, names):
        keys = {k for n in names for k in self.fusions.get(n, [n])}
        networks = sorted(keys.intersection(self.spatial))
        models = sorted({self.family.get(k, k) for k in keys.difference(networks)})
        return models, networks, any(self.rules.get(n, {}).get("kind") in ("stack_classes", "stack_groups")
                                     for n in names)

    def fuse(self, name, values, omit=None):
        started = time.perf_counter()
        members = [x for x in self.fusions[name] if x != omit]
        item = self.rules.get(name)
        if name == cd.compression.LEARNED:
            if omit:
                raise ValueError("Missing DINOv2 input requires retraining")
            score = benchmark.learned.predict(values, self.layer_fit)
        elif not item or item["kind"] == "mean":
            score = np.mean([values[k] for k in members], axis=0)
        else:
            columns = [self.parents.index(x) for x in members]
            if item["kind"].startswith("stack") and omit:
                raise ValueError("Missing input requires retraining")
            raw = np.zeros((len(values[members[0]]), len(self.norm["low"])))
            thresholds = np.zeros(raw.shape[1])
            for member, col in zip(members, columns):
                raw[:, col] = values[member]
                thresholds[col] = self.thresholds[member]
            score = fusion.predict(raw, values.get("context", raw[:, :0]), dict(item, columns=columns),
                                   self.norm, self.groups, self.models, thresholds)
        self.fusion_time[name] += time.perf_counter() - started
        return score


def group_jobs(study, jobs):
    groups = defaultdict(list)
    for job in jobs:
        row = study.by_id[job["event_id"]]
        groups[job["trial"], job["condition"], inputs.transition(row)].append(job)
    return groups


def prediction_blocks(study, folder, jobs, names, on_clean=False, with_classes=False):
    """Merge each pixel once, including class channels before the spatial binary maximum."""
    rows = [study.by_id[j["event_id"]] for j in jobs]
    lookup = {j["event_id"]: j for j in jobs}
    components = sorted({k for n in names for k in study.fusions.get(n, [n])})
    if study.sources(names)[2]:
        components.append("context")
    channels, flags = {}, []
    for key in components:
        size = len(study.data.categories) if key in study.spatial or key == "context" else 1
        channels[key] = slice(len(flags), len(flags) + size)
        flags.extend([key in study.native] * size)

    @lru_cache(maxsize=10)
    def item(eid):
        job = lookup[eid]
        row = study.by_id[eid]
        trial = job["trial"]
        key = job["unit_id"]
        path = folder
        if on_clean:
            trial = trial if trial != "past" else study.trial[eid]
            key = inputs.unit_key(row, trial, "clean")
        if trial != "H0" and (on_clean or job["condition"] == "clean"):
            path = study.root / "selection"
        original = maps.read_unit(folder / "inputs", job["unit_id"])[1]
        sample = study.data.load(row)
        mask = sample["geometry"] & original.get("visible", original["geometry"])
        truth = spatial.metrics.binary_target(sample["target"])
        if trial == "H0":
            truth = np.where(truth == 255, 255, 0).astype(np.uint8)
        bundles, stack = {}, []
        for component in components:
            parent = "spatial" if component in study.spatial else study.family.get(component, component)
            if component == "context":
                parent = "semantic_dino"
            if parent not in bundles:
                bundles[parent] = maps.read_unit(path / parent, key)[1]
            score = bundles[parent][component]
            stack.append(score[None] if score.ndim == 2 else score)
        labels = dict(support=mask, target=truth, class_targets=sample["target"] if with_classes else None)
        return labels, np.concatenate(stack)

    proxy = SimpleNamespace(categories=study.data.categories if with_classes else [],
                            groups=[], target=lambda eid: item(eid)[0])
    def reader(row):
        labels, scores = item(row["event_id"])
        return scores, labels["support"]
    for _, xy, scores, target, region, conflict in metrics.merged_blocks(
            proxy, rows, reader, flags, raw_classes=with_classes):
        if conflict[0].any():
            raise ValueError(f"Противоречивые метки COCO на перекрытии · {xy}")
        eligible = region & (target[0] != 255)
        if not eligible.any():
            continue
        values = {k: scores[sl][:, eligible].T for k, sl in channels.items()}
        for name in components:
            if name != "context":
                values[name] = values[name].max(1)
        yield xy, eligible, target[0][eligible], values, target[1:, eligible] if with_classes else None


def histogram(study, folder, jobs, names, on_clean=False, omissions=None, examples=None, class_hist=None):
    totals = {n: np.zeros((2, metrics.BINS), np.int64) for n in names}
    omit = omissions or {}
    for xy, mask, truth, values, layers in prediction_blocks(
            study, folder, jobs, names, on_clean, class_hist is not None):
        if layers is not None:
            # Keep overlapping positive memberships. Stable negatives already
            # have a common histogram in totals. Unknown/conflicting labels drop out.
            channels, pixels = np.nonzero((layers == 1) & (truth == 1))
        for name in names:
            if name in study.fusions:
                score = study.fuse(name, values, omit.get(name))
            else:
                score = values[name]
            if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
                raise ValueError(f"Недопустимая карта {name}")
            idx = np.ceil(score * (metrics.BINS-1)).astype(int)
            totals[name] += np.bincount(idx + metrics.BINS * truth.astype(int),
                                        minlength=2 * metrics.BINS).reshape(2, -1)
            if layers is not None and pixels.size:
                bins = class_hist[name]
                bins += np.bincount(channels * metrics.BINS + idx[pixels],
                                    minlength=bins.size).reshape(bins.shape)
            if examples is not None:
                examples[xy, name] = (mask, truth, score)
    for name in set(names) & study.fusions.keys():
        study.fusion_events[name] += 1
    return totals


def summarize(hist, cutoff, native):
    per_building = defaultdict(list)
    for key, counts in hist.items():
        if counts.sum():
            per_building[key[0]].append(counts)
    result = {}
    for building, tables in per_building.items():
        row = metrics.metrics(sum(tables), cutoff, native)
        row["alarm"] = float(np.mean([metrics.metrics(t, cutoff, native)["fp"] > 0 for t in tables]))
        row["pairs"] = len(tables)
        result[building] = row
    if not result:
        return {}
    macro = {k: sum(row[k] for row in result.values()) for k in (
        "pairs", "tp", "fp", "tn", "fn", "known_pixels", "positive_pixels")}
    for field in MEASURES:
        nums = [row[field] for row in result.values() if row[field] is not None]
        macro[field] = float(np.mean(nums)) if nums else None
        macro["n_" + field] = len(nums)
    result["ALL"] = macro
    return result


def choose(study, folder, jobs, done, frozen):
    groups = group_jobs(study, jobs)
    study.trial = {j["event_id"]: j["trial"] for j in jobs}
    methods = study.candidates(done)
    gathered, ranking = {}, []
    classes = diagnostics.ClassReport(study.data.categories)
    for level in ("raw", "fusion"):
        names = [name for name in methods if (name in study.fusions) == (level == "fusion")]
        if not names:
            continue
        # One positive histogram per building and class, independent of the
        # binary threshold choice. No additional inference or per-class fit.
        def empty_hist():
            return np.zeros((len(study.data.categories), metrics.BINS), np.int64)

        per_class = defaultdict(lambda: defaultdict(empty_hist))
        for (_, _, key), events in tqdm(groups.items(), desc=f"Чистые переходы · {level}"):
            current = histogram(study, folder, events, names, class_hist=per_class[key[0]])
            for name, hist in current.items():
                gathered.setdefault(name, {})[key] = hist
        for name in names:
            tables = gathered[name]
            if not sum(h.sum() for h in tables.values()):
                continue
            if frozen:
                cutoff = frozen["thresholds"][name]
            elif name in study.native:
                cutoff = .5
            else:
                buildings = defaultdict(lambda: np.zeros((1, 2, metrics.BINS), np.int64))
                for key, table in tables.items():
                    buildings[key[0]][0] += table
                cutoff = metrics.calibrate(buildings)["threshold"]
            study.thresholds[name] = cutoff
            scores = summarize(tables, cutoff, name in study.native)
            for owner, score in scores.items():
                ranking.append(dict(building=owner, method=name, group=methods[name], threshold=cutoff, **score))
                if owner != "ALL":
                    bins = per_class[owner][name]
                    first = round(cutoff * (metrics.BINS - 1)) + 1
                    classes.add(name, study.part, owner, bins.sum(axis=1), bins[:, first:].sum(axis=1),
                                score["fp"], score["tn"])
    winners = {}
    for group in ("single", "fusion", "history"):
        pool = [r for r in ranking if r["building"] == "ALL" and r["group"] == group and r["f1"] is not None]
        if frozen:
            winners = frozen["winners"]
        elif pool:
            best = min(pool, key=lambda x: (-x["f1"], x["fpr"] if x["fpr"] is not None else 2, x["method"]))
            winners[group] = best["method"]
        else:
            note = f"{group} · нет завершённых сопоставимых карт с определённым F1"
            if note not in study.notes:
                study.notes.append(note)
    if frozen and set(frozen["thresholds"]) != set(study.thresholds):
        raise ValueError("Набор методов отличается от VAL")
    control = frozen["fixed"] if frozen else None
    if not frozen:
        fixed = [r for r in ranking if r["building"] == "ALL" and r["method"] in study.fusions
                 and r["method"] != cd.compression.LEARNED
                 and r["f1"] is not None and not study.rules.get(r["method"], {}).get("kind", "").startswith("stack")]
        if fixed:
            control = min(fixed, key=lambda r: (-r["f1"], r["fpr"] if r["fpr"] is not None else 2, r["method"]))["method"]
    selected = dict(fixed=control, winners=winners, thresholds=study.thresholds, part=study.part, lock=study.lock,
                    events=[j["event_id"] for j in jobs], coverage=study.coverage,
                    size=frozen["size"] if frozen else inputs.candidate_size_bins(data_for(study.shared, "train")),
                    completed=done, ranking=ranking, notes=study.notes)
    if selected["thresholds"]:
        cd.write_settings(study.root / SELECTION, selected)
    selected["class_results"] = classes.rows()
    print("Выбор по чистому VAL", winners)
    return selected, gathered


def differences(tables, before, study, condition, trial, method, cutoff=None, reference=None):
    ref = reference or method
    threshold = study.thresholds[method] if cutoff is None else cutoff
    left = summarize(before, study.thresholds[ref], ref in study.native)
    right = summarize(tables, threshold, method in study.native)
    for building in sorted(right):
        a, b = left[building], right[building]
        if (a["known_pixels"], a["positive_pixels"]) != (b["known_pixels"], b["positive_pixels"]):
            raise ValueError("Разная площадь или цель парного сравнения")
        record = dict(trial=trial, condition=condition, method=method, reference=ref, building=building,
                      threshold=threshold, **b)
        if trial == "H0":
            record["f1"] = a["f1"] = None
        for key in MEASURES:
            x, y = a[key], record[key]
            record["clean_" + key] = x
            record["delta_" + key] = None if x is None or y is None else y - x
        yield record


def compare(study, folder, jobs, names, past):
    groups = group_jobs(study, jobs)
    by_condition = defaultdict(dict)
    geometry, samples = [], {}
    for (trial, condition, key), batch in tqdm(groups.items(), desc="Парное сравнение"):
        clean = histogram(study, folder, batch, names, on_clean=True)
        changed = clean if condition == "clean" else histogram(study, folder, batch, names)
        by_condition[trial, condition][key] = (clean, changed)
        n = next(iter(clean.values())).sum()
        if condition == "clean" or (trial, key) not in samples:
            samples[trial, key] = n
        geometry.append(dict(trial=trial, condition=condition, building=key[0], view=key[1],
                             early=key[2], late=key[3], known=int(n), crops=len(batch),
                             actual_occlusion=batch[0].get("actual_occlusion")))
    output, pictures = [], []
    for (trial, condition), group in by_condition.items():
        for name in names:
            clean = {k: v[0][name] for k, v in group.items()}
            changed = {k: v[1][name] for k, v in group.items()}
            records = list(differences(changed, clean, study, condition, trial, name))
            for row in records:
                row["not_applicable_crops"] = len(study.rows) - sum(
                    len(groups[trial, condition, k]) for k in group) if past else 0
            output.extend(records)
            for key, counts in clean.items():
                if condition == "clean" or not counts.sum():
                    continue
                def score(table):
                    result = metrics.metrics(table, study.thresholds[name], name in study.native)
                    if trial in ("H0", "stable"):
                        return -result["fpr"] if result["fpr"] is not None else None
                    return result["f1"]
                a, b = score(counts), score(changed[key])
                if a is not None and b is not None:
                    pictures.append((b-a, trial, condition, key, name, a, b))
    for row in geometry:
        trial = row["trial"]
        key = tuple(row[k] for k in ("building", "view", "early", "late"))
        total = samples[trial, key] if not past else row["known"]
        row["coverage_loss"] = 1 - row["known"] / total if total else None
    ranked = sorted(pictures)
    picks = [p for p in ranked if p[0] < 0][:2] + [p for p in reversed(ranked) if p[0] > 0][:2]
    cards = []
    for delta, trial, condition, key, name, a, b in picks:
        batch = groups[trial, condition, key]
        first, last = {}, {}
        histogram(study, folder, batch, [name], True, examples=first)
        histogram(study, folder, batch, [name], examples=last)
        if not first:
            continue
        xy = max(first, key=lambda x: np.abs(first[x][2] - last[x][2]).sum())
        mask, truth, score = first[xy]
        left, right, altered = [np.zeros((*mask.shape, 3), np.uint8) for _ in range(3)]
        for job in batch:
            row = study.by_id[job["event_id"]]
            ref, late = study.data.rgb_pair(row)
            values = maps.read_unit(folder / "inputs", job["unit_id"])[1]
            if trial == "H0":
                late = ref
            x, y, w, h = row["bbox_xywh"]
            x, y = x - 256 * xy[0], y - 256 * xy[1]
            if max(x, y) >= 256 or min(x+w, y+h) <= 0:
                continue
            dst = np.s_[max(y, 0):min(y+h, 256), max(x, 0):min(x+w, 256)]
            src = np.s_[max(-y, 0):min(256-y, h), max(-x, 0):min(256-x, w)]
            for dest, rgb in zip((left, right, altered), (ref, late, values.get("rgb", late))):
                dest[dst] = rgb[src]
        metric = "FPR" if trial in ("H0", "stable") else "F1"
        desc = f"{key[0]} · {key[2]}→{key[3]} · {trial} · {condition} · {name} · {metric} {abs(a):.3f} → {abs(b):.3f}"
        cards.append(report.example(desc, left, right, altered, mask, truth, score, last[xy][2]))
    return dict(results=output, coverage=geometry, examples=cards)


def contributions(study, selected, jobs, clean):
    result = []
    for name in ("pair", "mean", "convgru"):
        if name in clean and "convgru-last" in clean:
            result.extend(differences(clean[name], clean["convgru-last"], study, "versus_last",
                                      "history", name, reference="convgru-last"))
    for name, tables in clean.items():
        if name not in {*selected["winners"].values(), "convgru", "convgru-last", "ssim", "rgb_diff"}:
            continue
        cuts = selected["size"]["cuts"]
        if not cuts:
            continue
        for i, size in enumerate(("small", "medium", "large")):
            subset = {k: x for k, x in tables.items() if x[1].sum() and np.searchsorted(cuts, x[1].sum()) == i}
            result.extend(differences(subset, subset, study, size, "size", name))
    best = selected["winners"].get("fusion")
    fixed = selected["fixed"]
    if best and best != fixed:
        study.notes.append(f"{best} · для исключения входа нужен отдельный пересчёт весов. Проверяем фиксированное правило.")
    if fixed:
        for member in study.fusions[fixed]:
            reduced = {}
            for (_, _, key), batch in group_jobs(study, jobs).items():
                reduced[key] = histogram(study, study.root / "selection", batch, [fixed],
                                         omissions={fixed: member})[fixed]
            result.extend(differences(reduced, clean[fixed], study, "without_" + member, "sources", fixed))
    return result


def run(root, args):
    source = root / "pipeline_full"
    with cache_lock(source / "cd"):
        plan, test_path = cd.gate.locked(source)
        base = test_path if args.test else source / "cd" / cd.gate.DEV
        frozen = None
        if args.test:
            chosen = source / "cd" / cd.gate.DEV / STUDY / SELECTION
            if not chosen.is_file() or read_json(chosen)["lock"] != sha256(chosen.parents[1] / cd.gate.LOCK):
                raise ValueError(f"Нет актуального {chosen} · workflow benchmark cd-all --select")
            frozen = read_json(chosen)
            if not (base / "labels/index.json").exists():
                raise ValueError(f"Нет {base / 'labels/index.json'} · workflow benchmark cd-all --full --test")
        if "labels" not in plan["stages"]:
            raise ValueError("Нужны признаки и маски историй · workflow benchmark cd-all --full без --pairs-only")
        study = Study(source, plan, base, args.test)
        if not study.rows:
            print("Нет общих последних переходов с историей. Выбор невозможен.")
            return 1
        if args.robustness:
            rows, coverage = inputs.select(study.data, args.per_building)
            sample_path = study.root / f"robust-{args.per_building}" / "2026-12-29-sample.json"
            cd.write_settings(sample_path, dict(events=[r["event_id"] for r in rows], split=study.part,
                                                selection="sha256(building,view,years)", coverage=coverage))
        selected_path = study.root / SELECTION
        prior = read_json(selected_path) if selected_path.exists() else frozen
        requested = prior["completed"] if prior else [*plan["methods"], "rgb_diff", "ssim"]
        pair = [m for m in dict.fromkeys(requested) if m not in (*cd.compression.FUSIONS,
                "spatial") and m in (*plan["methods"], "rgb_diff", "ssim")]
        if prior:
            if prior["lock"] != study.lock:
                raise ValueError(f"Изменилась основная очередь. Сохраните прежний {study.root} отдельно и повторите --select.")
            study.notes = list(prior["notes"])
        folder = study.root / "selection"
        jobs, done = build_stage(folder, "selection", study, study.rows, pair,
                                 study.spatial if not prior or "spatial" in requested else [],
                                 any(x["kind"] in {"stack_classes", "stack_groups"} for x in study.rules.values()))
        if prior and done != prior["completed"]:
            raise ValueError(f"Изменился состав готовых карт · {selected_path}")
        selected, clean = choose(study, folder, jobs, done, prior)
        if not selected["thresholds"]:
            print("Нет сопоставимых карт. Рейтинг не построен.")
            return 1
        if args.robustness or args.history_analysis:
            report.render(study.root, selected, study.costs.copy())
        if args.robustness:
            names = list(dict.fromkeys([*selected["winners"].values(),
                                        *(n for n in ("rgb_diff", "ssim", "convgru", "convgru-last")
                                          if n in study.thresholds)]))
            folder = study.root / f"robust-{args.per_building}"
            tasks, _ = build_stage(folder, "robust", study, rows, *study.sources(names))
            output = compare(study, folder, tasks, names, False)
            output["sample"] = coverage
            output["notes"] = [f"Помехи · {coverage['transitions']} переходов, {coverage['buildings']} зданий. "
                               f"Лимит на здание · {args.per_building or 'все'}."]
            write_json(study.root / "2026-12-29-robust.json", output)
            if args.history_analysis:
                report.render(study.root, selected, study.costs.copy())
        if args.history_analysis:
            names = [n for n in ("convgru", "convgru-last") if n in study.thresholds]
            output = dict(results=[], coverage=[], examples=[])
            if names:
                short = sum(len(r["observations"]) < 4 for r in study.rows)
                study.notes.append(f"Для перестановки ранних дат неприменимо {short} из {len(study.rows)} участков.")
                folder = study.root / "past"
                tasks, _ = build_stage(folder, "history", study, study.rows, [], names, False)
                output = compare(study, folder, tasks, names, True)
            else:
                study.notes.append("Нет готовых карт ConvGRU и ConvGRU-Last для вмешательств в прошлое.")
            output["results"].extend(contributions(study, selected, jobs, clean))
            output["notes"] = study.notes
            write_json(study.root / "2026-12-29-past.json", output)
        for method, seconds in study.fusion_time.items():
            n = study.fusion_events[method]
            study.costs.append(dict(method=method, stage="fusion only", seconds=seconds, calls=n,
                                    s_per_event=seconds / n if n else None))
        report.render(study.root, selected, study.costs)
        return 0
