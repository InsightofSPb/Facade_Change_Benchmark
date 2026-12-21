"""CPU-only, immutable preparation and browser review of real VAL robustness pairs."""
from __future__ import annotations

import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from facade_change.augmentations import apply_nuisance, render_state
from facade_change.saved_geometry import FrameSampler
from . import real_gt_metrics
from .robustness_common import (CONDITIONS, SCHEMA_VERSION, atomic_json, atomic_npz,
                                digest, load_pair, load_prepared, load_selection,
                                read_json, safe_path, sha256)

CONDITION_SPECS = [
    {"id": "exposure", "kind": "exposure", "gain": .75},
    {"id": "shadow", "kind": "shadow", "template": "diagonal", "strength": .35, "edge_width": .035},
]
COLORS = [(230, 70, 70), (55, 150, 225), (240, 180, 40), (110, 190, 70),
          (180, 90, 210), (40, 190, 180), (230, 100, 170), (160, 130, 80),
          (100, 100, 230), (210, 160, 210), (180, 210, 70), (80, 180, 130),
          (250, 135, 45), (125, 90, 180), (170, 80, 105), (65, 130, 150)]


def _validate_category_mapping(categories, mapping):
    """Accept PreparedData's record list and legacy dictionaries without reordering channels."""
    message = "Порядок COCO-категорий не совпадает с каналами битовой маски"
    if isinstance(mapping, dict):
        entries = list(mapping.items())
    elif isinstance(mapping, list):
        if any(not isinstance(row, dict) or set(row) != {"category_id", "channel"} for row in mapping):
            raise ValueError("Некорректная запись category_to_channel")
        entries = [(row["category_id"], row["channel"]) for row in mapping]
    else:
        raise ValueError("category_to_channel должен быть списком записей или словарём")
    normalized = {}
    for category_id, channel in entries:
        if (type(category_id) not in (int, str) or type(channel) is not int
                or str(category_id) in normalized):
            raise ValueError("Неоднозначное соответствие COCO-категорий и каналов")
        normalized[str(category_id)] = channel
    expected = {str(category["id"]): index for index, category in enumerate(categories)}
    if len(expected) != len(categories) or normalized != expected:
        raise ValueError(message)


def _validate_frame(frame):
    rgb, support, packed = (frame[key] for key in ("rgb", "support", "packed"))
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or support.dtype != np.bool_ or support.shape != rgb.shape[:2]
            or packed.dtype != np.uint16 or packed.shape != support.shape):
        raise ValueError("Некорректная RGB-решётка, поддержка или COCO-битовая маска")


def _saved_rgb(run, record):
    path = safe_path(run, record["artifact_path"])
    if sha256(path) != record["artifact_sha256"]:
        raise ValueError("Изменился SHA-256 исходной RGB-DIFF карты: " + record["unit_id"])
    # Never deserialize score arrays, original placeholder labels or memory objects.
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in ("reference", "source", "support")}


def _overlap(first, second):
    if (first.get("view_id"), first.get("reference_year"), first.get("source_year")) != (
            second.get("view_id"), second.get("reference_year"), second.get("source_year")):
        return 0.
    a, b = first.get("crop_xywh"), second.get("crop_xywh")
    if not a or not b:
        return float(first["sequence_id"] == second["sequence_id"])
    area = max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0])) * max(0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
    return area / max(1, min(a[2]*a[3], b[2]*b[3]))


def recommend(pairs, limit=12, per_facade=2):
    """Deterministic GT-only enrichment with facade balance; never reads model scores."""
    groups = defaultdict(list)
    for row in pairs:
        if row["status"] == "ready" and row["positive_pixels"] > 0:
            groups[row["building_id"]].append(row)
    chosen, seen_channels = [], set()
    for _ in range(per_facade):
        for building in sorted(groups):
            candidates = [row for row in groups[building] if row not in chosen]
            if not candidates or len(chosen) >= limit:
                continue
            same = [row for row in chosen if row["building_id"] == building]
            def rank(row):
                years = (row.get("reference_year"), row.get("source_year"))
                new_date = all(years != (old.get("reference_year"), old.get("source_year")) for old in same)
                return (-len(set(row["changed_channels"]) - seen_channels), -int(new_date),
                        max((_overlap(row, old) for old in same), default=0.),
                        -row["positive_pixels"], row["pair_id"])
            best = min(candidates, key=rank)
            chosen.append(best)
            seen_channels.update(best["changed_channels"])
    return {row["pair_id"] for row in chosen}


def _overlay(rgb, labels):
    result = rgb.astype(np.float32).copy()
    result[labels == 1] = result[labels == 1] * .35 + np.array([255, 40, 40]) * .65
    unknown = labels == 255
    yy, xx = np.indices(labels.shape)
    hatch = unknown & (((xx + yy) % 12) < 4)
    result[hatch] = result[hatch] * .3 + np.array([135, 135, 135]) * .7
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


def _semantic(rgb, bits, support, count):
    colors = np.zeros_like(rgb, np.float32)
    memberships = np.zeros(bits.shape, np.float32)
    for channel in range(count):
        selected = support & ((bits & (1 << channel)) != 0)
        colors[selected] += COLORS[channel]
        memberships[selected] += 1
    selected = memberships > 0
    output = rgb.astype(np.float32).copy()
    output[selected] = .45 * output[selected] + .55 * colors[selected] / memberships[selected, None]
    return np.rint(np.clip(output, 0, 255)).astype(np.uint8)


def _previews(out, row, arrays, category_count):
    images = {"reference": arrays["reference"], "source": arrays["source"],
              "gt": _overlay(arrays["source"], arrays["labels"]),
              "reference_classes": _semantic(arrays["reference"], arrays["reference_bits"], arrays["support"], category_count),
              "source_classes": _semantic(arrays["source"], arrays["source_bits"], arrays["support"], category_count),
              "exposure": arrays["exposure"], "shadow": arrays["shadow"]}
    paths = {}
    for name, image in images.items():
        relative = f"images/{row['pair_id']}-{name}.png"
        Image.fromarray(image).save(out / relative)
        paths[name] = relative
    return paths


def _gallery(out, manifest, manifest_sha):
    escaped = lambda value: html.escape(str(value), quote=True)
    captions = {"reference": "Раньше — RGB", "source": "Позже — RGB", "gt": "GT: изменение набора классов",
                "reference_classes": "Классы раньше", "source_classes": "Классы позже",
                "exposure": "Позже + экспозиция ×0,75", "shadow": "Позже + мягкая тень"}
    cards = []
    for row in manifest["pairs"]:
        valid = row["status"] == "ready"
        state = "positive" if row.get("positive_pixels", 0) else "no_event" if row.get("negative_pixels", 0) else "unknown"
        if not valid:
            state = "excluded"
        figures = "".join(f'<figure><a href="{escaped(path)}" target="_blank"><img loading="lazy" src="{escaped(path)}" alt="{escaped(captions[name])}"></a><figcaption>{escaped(captions[name])}</figcaption></figure>'
                          for name, path in row.get("previews", {}).items())
        years = f'{row.get("reference_year", "?")} → {row.get("source_year", "?")}'
        disabled = "" if valid else " disabled"
        reason = f'<p class="error">Исключено: {escaped(row.get("exclusion_reason"))}</p>' if not valid else ""
        change_names = [str(manifest["categories"][channel]["name"]) for channel in row.get("changed_channels", [])]
        cards.append(f'<section class="pair" data-building="{escaped(row["building_id"])}" data-state="{state}">'
                     f'<h2><label><input type="checkbox" class="choose" value="{escaped(row["pair_id"])}"{disabled}> '
                     f'{escaped(row["building_id"])} · {escaped(years)}</label></h2>'
                     f'<p>{escaped(row["sequence_id"])} · наблюдение {escaped(row["frame"])} '
                     f'{"· рекомендовано" if row.get("recommended") else ""}</p>'
                     f'<p>Изменение GT: {row.get("positive_pixels", 0)} px; без изменения: {row.get("negative_pixels", 0)} px; '
                     f'не оценивается: {row.get("ignored_pixels", 0)} px. Классы переходов: {escaped(", ".join(change_names) or "—")}.</p>'
                     f'{reason}<div class="panels">{figures}</div></section>')
    options = ''.join(f'<option value="{escaped(value)}">{escaped(value)}</option>'
                      for value in sorted({row["building_id"] for row in manifest["pairs"]}))
    legend = ' '.join(f'<span><i style="background:rgb{COLORS[i]}"></i>{escaped(cat["name"])}</span>'
                      for i, cat in enumerate(manifest["categories"]))
    payload = {"manifest_sha256": manifest_sha, "recommended": [row["pair_id"] for row in manifest["pairs"] if row.get("recommended")],
               "pairs": {row["pair_id"]: {"building_id": row["building_id"], "ready": row["status"] == "ready"} for row in manifest["pairs"]}}
    encoded = json.dumps(payload, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    page = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Проверка реальных пар перед тестом устойчивости</title><style>
body{font:15px system-ui;margin:22px;background:#f1f3f5;color:#18212b}header,.pair{background:white;padding:18px;margin-bottom:20px;border-radius:8px}
.toolbar{position:sticky;top:0;background:#e9eef5;padding:12px;z-index:5;box-shadow:0 2px 5px #bbb}button,select{font:inherit;margin:4px;padding:7px}h2{font-size:19px}
.panels{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:290px}img{width:100%;height:auto}figcaption{padding:5px}input{width:20px;height:20px}
.legend span{display:inline-block;margin:5px}.legend i{display:inline-block;width:14px;height:14px;margin-right:5px}.error{color:#b00020}.pair[hidden]{display:none}
</style><header><h1>Реальные VAL-пары: просмотр до запуска GPU</h1>
<p>Все доступные пары RGB-DIFF / PREVIOUS из фиксированного снимка; TEST не используется. Галерея не выполняет inference.
Выберите пары вручную или начните с рекомендации. Выбор по GT обогащён изменениями: это диагностический эксперимент, не репрезентативная оценка всей выборки.</p>
<p><b>Красный:</b> изменение аннотированного набора классов. <b>Серая штриховка:</b> неизвестная разметка, вне геометрической поддержки или допуск границы.
Отсутствие аннотации не считается здоровым фоном. Изменение разметки после совмещения требует визуальной проверки; убедитесь, что это не ошибка геометрии.</p>
<p>Накладываемые возмущения: линейная экспозиция ×0,75 и фиксированная мягкая диагональная тень (ослабление до 35%). GT и координаты неизменны.
H0: поздний снимок против его возмущения. Реальная пара: ранний снимок против возмущённого позднего. Нулевой GT допустим; полностью неизвестный GT не даёт реальных P/R/F1.</p>
<p>Откройте изображения кликом для исходного размера. В семантических панелях пересекающиеся классы смешиваются по цвету; метки сохраняются независимо.</p><div class="legend">''' + legend + '''</div></header>
<div class="toolbar"><button id="recommended">Выбрать рекомендованные (до 12)</button><button id="clear">Снять выбор</button>
<select id="building"><option value="">Все фасады</option>''' + options + '''</select>
<select id="state"><option value="">Все пары</option><option value="positive">Есть изменение GT</option><option value="no_event">Нет изменения GT</option><option value="unknown">GT неизвестен</option><option value="excluded">Исключённые</option></select>
<button id="export">Скачать reviewed_selection.json</button><p id="count" aria-live="polite"></p></div>''' + ''.join(cards) + '''
<script id="review-data" type="application/json">''' + encoded + '''</script><script>
const data=JSON.parse(document.getElementById('review-data').textContent);
const boxes=Array.from(document.querySelectorAll('.choose'));
function chosen(){return boxes.filter(b=>b.checked&&!b.disabled).map(b=>b.value).sort();}
function update(){const ids=chosen();const n=ids.length;const facades=new Set(ids.map(id=>data.pairs[id].building_id)).size;
 document.getElementById('count').textContent=`Выбрано ${n} пар / ${facades} фасадов. ${4*n} возмущённых сравнений на метод + ${n} исходных (кэш при совпадении); всего ${5*n} задач на метод. Фильтр не снимает скрытый выбор.`;}
boxes.forEach(b=>b.addEventListener('change',update));
document.getElementById('recommended').onclick=()=>{const ids=new Set(data.recommended);boxes.forEach(b=>b.checked=!b.disabled&&ids.has(b.value));update();};
document.getElementById('clear').onclick=()=>{boxes.forEach(b=>b.checked=false);update();};
function filter(){const b=document.getElementById('building').value,s=document.getElementById('state').value;
 document.querySelectorAll('.pair').forEach(e=>e.hidden=Boolean((b&&e.dataset.building!==b)||(s&&e.dataset.state!==s)));}
document.getElementById('building').onchange=filter;document.getElementById('state').onchange=filter;
document.getElementById('export').onclick=()=>{const ids=chosen();if(!ids.length){alert('Выберите хотя бы одну пару после просмотра.');return;}
 const selection={schema_version:1,kind:'real_robustness_selection',manifest_sha256:data.manifest_sha256,pair_ids:ids,reviewed:true};
 const url=URL.createObjectURL(new Blob([JSON.stringify(selection,null,2)+'\\n'],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download='reviewed_selection.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};update();
</script></html>'''
    (out / "gallery.html").write_text(page, encoding="utf-8")


def prepare(run_path, snapshot_path, out_path, repo_path=None, boundary_tolerance=0, input_adapter=None):
    """Freeze ALL real VAL previous pairs, reconstruct annotation GT, and export review."""
    root, snapshot, out = [Path(value).expanduser().resolve() for value in (run_path, snapshot_path, out_path)]
    repo = Path(repo_path).expanduser().resolve() if repo_path else Path(__file__).resolve().parents[2]
    if type(boundary_tolerance) is not int or boundary_tolerance not in (0, 2):
        raise ValueError("Допуск границ должен быть 0 или 2 пикселя")
    if out.exists() or any(out == p or p in out.parents or out in p.parents for p in (root, snapshot)):
        raise FileExistsError("Нужен новый отдельный каталог подготовки вне исходного запуска и снимка")
    paths = [snapshot / "2026-10-17_source_units.json", snapshot / "2026-10-17_quick_summary.json",
             root / "resolved_config.json", root / "experiment_contract.json"]
    metadata = {str(path): sha256(path) for path in paths}
    records, summary, config, contract = map(read_json, paths)
    if Path(summary["source_run"]).expanduser().resolve() != root:
        raise ValueError("Снимок относится к другому исходному запуску")
    if contract.get("config") != config:
        raise ValueError("Конфигурация отличается от замороженного контракта")
    baseline = [row for row in records if (row.get("domain"), row.get("split"), row.get("method"), row.get("mode"))
                == ("real", "val", "rgb_diff", "previous") and row.get("frame", 0) >= 1]
    indexed = {}
    for row in baseline:
        key = row["sequence_id"], row["frame"]
        if key in indexed or row.get("target") != "step_event" or row.get("variant") != "frozen":
            raise ValueError("Дублирующаяся или некорректная RGB-DIFF единица")
        if row["sequence_id"] not in contract.get("sequence_ids", []):
            raise ValueError("История отсутствует в замороженном контракте")
        if not row.get("building_id"):
            raise ValueError("Для реальной пары не указан фасад")
        indexed[key] = row
    ready = [row for row in baseline if row.get("status") == "completed"]
    selected = sorted({row["sequence_id"] for row in ready})
    if not selected:
        raise ValueError("Нет завершённых реальных VAL-пар RGB-DIFF / PREVIOUS")
    print(f"CPU: восстанавливаем {len(ready)} пар из {len(selected)} реальных VAL-историй; все кандидаты попадут в галерею.", flush=True)
    sequences, loader, provenance = (input_adapter(config, selected, contract) if input_adapter else
                                    real_gt_metrics.default_adapter(config, selected, contract, repo, boundary_tolerance,
                                                                    decoded_cache_bytes=512 * 1024 * 1024))
    if set(sequences) != set(selected):
        raise ValueError("Адаптер восстановил другую выборку историй")
    categories = provenance["categories"]
    if not 1 <= len(categories) <= 16:
        raise ValueError("Нужно от 1 до 16 категорий COCO")
    category_to_channel = provenance.get("category_to_channel", {str(cat["id"]): i for i, cat in enumerate(categories)})
    _validate_category_mapping(categories, category_to_channel)
    out.mkdir(parents=True)
    for directory in ("pairs", "images"):
        (out / directory).mkdir()
    state = {"schema_version": 1, "kind": "real_robustness_preparation", "status": "preparing",
             "source_run": str(root), "snapshot": str(snapshot), "completed_pairs": 0,
             "processed_pairs": 0, "total_pairs": len(baseline)}
    atomic_json(out / "run.json", state)
    pairs = []
    try:
        ordered = sorted(baseline, key=lambda row: (row["building_id"], row["sequence_id"], row["frame"]))
        current_id, cached = None, {}
        for number, source_row in enumerate(tqdm(ordered, desc="Prepare real robustness", unit="pair", dynamic_ncols=True), 1):
            state["processed_pairs"] = number
            identifier, frame = source_row["sequence_id"], source_row["frame"]
            row = {"pair_id": "pair-" + digest([identifier, frame])[:24], "sequence_id": identifier,
                   "frame": frame, "building_id": source_row["building_id"], "source_unit_id": source_row["unit_id"],
                   "recommended": False, "status": "excluded", "positive_pixels": 0, "negative_pixels": 0,
                   "ignored_pixels": 0, "changed_channels": []}
            if source_row.get("status") != "completed":
                row["exclusion_reason"] = "Исходная RGB-DIFF единица не завершена: " + str(source_row.get("status"))
                pairs.append(row)
                atomic_json(out / "run.json", state)
                tqdm.write(f"[{number}/{len(ordered)}] {identifier} frame {frame}: исключено — {row['exclusion_reason']}")
                continue
            sequence = sequences[identifier]
            if sequence.get("split") != "val" or sequence.get("domain") != "real" or sequence.get("building_id") != row["building_id"]:
                raise ValueError("История не является реальной VAL-историей указанного фасада")
            if not 1 <= frame < len(sequence["frames"]):
                raise ValueError("Номер кадра выходит за пределы восстановленной истории")
            if current_id != identifier:
                current_id, cached = identifier, {}
            for index in (frame-1, frame):
                if index not in cached:
                    cached[index] = loader(sequence, index)
                    _validate_frame(cached[index])
            previous, current = cached[frame-1], cached[frame]
            cached = {frame: current}
            support = previous["support"] & current["support"]
            saved = _saved_rgb(root, source_row)
            if any(not np.array_equal(saved[name], expected) for name, expected in (
                    ("reference", previous["rgb"]), ("source", current["rgb"]), ("support", support))):
                raise ValueError("Восстановленные RGB/support не совпадают с исходной картой: " + source_row["unit_id"])
            if boundary_tolerance:
                radius = boundary_tolerance
                if "packed_halo" not in previous or "packed_halo" not in current:
                    raise ValueError("Допуск границ требует COCO-контекста за краями кропа")
                labels = real_gt_metrics.derive_labels(previous["packed_halo"], current["packed_halo"],
                    np.pad(support, radius), len(categories), radius)[radius:-radius, radius:-radius].copy()
            else:
                labels = real_gt_metrics.derive_labels(previous["packed"], current["packed"], support, len(categories))
            row.update(view_id=sequence.get("view_id"), crop_xywh=sequence.get("crop_xywh"),
                       reference_year=sequence["frames"][frame-1].get("year"), source_year=sequence["frames"][frame].get("year"),
                       reference_image_id=sequence["frames"][frame-1].get("image_id"), source_image_id=sequence["frames"][frame].get("image_id"),
                       positive_pixels=int((labels == 1).sum()), negative_pixels=int((labels == 0).sum()),
                       ignored_pixels=int((labels == 255).sum()), geometric_pixels=int(support.sum()))
            row["years"] = [row["reference_year"], row["source_year"]]
            changes = previous["packed"] ^ current["packed"]
            row["changed_channels"] = [i for i in range(len(categories)) if np.any((labels == 1) & ((changes & (1 << i)) != 0))]
            if not support.any() or min(support.shape) < 8:
                row["exclusion_reason"] = "Нет общей поддержки или кроп меньше 8 пикселей"
                pairs.append(row)
                atomic_json(out / "run.json", state)
                tqdm.write(f"[{number}/{len(ordered)}] {identifier} frame {frame}: исключено — {row['exclusion_reason']}")
                continue
            arrays = {"reference": previous["rgb"], "source": current["rgb"], "support": support, "labels": labels,
                      "reference_bits": previous["packed"], "source_bits": current["packed"]}
            parameters = {}
            for spec in CONDITION_SPECS:
                result = apply_nuisance(current["rgb"], support, spec)
                if not np.array_equal(result["support"], support):
                    raise ValueError("Фотометрическое возмущение изменило поддержку")
                arrays[spec["id"]] = result["rgb"]
                parameters[spec["id"]] = result["parameters"]
            relative = "pairs/" + row["pair_id"] + ".npz"
            atomic_npz(out / relative, arrays)
            row.update(status="ready", artifact_path=relative, artifact_sha256=sha256(out / relative), nuisance_parameters=parameters)
            row["previews"] = _previews(out, row, arrays, len(categories))
            pairs.append(row)
            state["completed_pairs"] += 1
            atomic_json(out / "run.json", state)
            tqdm.write(f"[{number}/{len(ordered)}] {row['building_id']} {identifier} frame {frame}: GT+ {row['positive_pixels']}, GT− {row['negative_pixels']}; сохранено.")
        # A concurrently changed snapshot must never produce a reviewable manifest.
        if any(sha256(path) != expected for path, expected in metadata.items()):
            raise ValueError("Исходные метаданные изменились во время подготовки")
        recommended = recommend(pairs)
        for row in pairs:
            row["recommended"] = row["pair_id"] in recommended
        manifest = {"schema_version": 1, "kind": "real_robustness_prepared", "source_run": str(root), "snapshot": str(snapshot),
                    "repo_path": str(repo), "metadata_sha256": metadata, "source_config": config,
                    "source_contract_sha256": metadata[str(paths[3])], "source_contract": contract,
                    "source_summary": summary, "source_records": records, "categories": categories,
                    "category_to_channel": category_to_channel, "conditions": [spec["id"] for spec in CONDITION_SPECS],
                    "condition_specs": CONDITION_SPECS, "boundary_tolerance": boundary_tolerance,
                    "gt_provenance": provenance, "pairs": pairs,
                    "scope": "real VAL PREVIOUS annotation-set transitions; photometric nuisances; GT-enriched review, no TEST",
                    "recommendation_policy": "up to 12 positives; up to 2/facade; round-robin facades; changed-class/date diversity, then overlap and positive area; no method scores",
                    "preparation_code_sha256": sha256(Path(__file__)),
                    "summary": {"pairs": len(pairs), "ready_pairs": sum(row["status"] == "ready" for row in pairs),
                                "facades": len({row["building_id"] for row in pairs}), "recommended_pairs": len(recommended)}}
        pending_manifest = out / ".manifest.pending.json"
        atomic_json(pending_manifest, manifest)
        manifest_sha = sha256(pending_manifest)
        _gallery(out, manifest, manifest_sha)
        pending_manifest.replace(out / "manifest.json")
        state.update(status="prepared_awaiting_review", manifest_sha256=manifest_sha, **manifest["summary"])
        atomic_json(out / "run.json", state)
        print(f"Готово: {manifest['summary']['ready_pairs']} пар / {manifest['summary']['facades']} фасадов. Галерея: {out / 'gallery.html'}", flush=True)
        return manifest
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(out / "run.json", state)
        raise


def reviewed_pair(prepared, selection, pair_id, fingerprints, *, fixture=False):
    """Resolve just one reviewed transition. The source unit owns its split."""
    path = Path(prepared).expanduser().resolve()
    fingerprints.add(path / "manifest.json" if path.is_dir() else path)
    fingerprints.add(selection)
    root, manifest = load_prepared(path)
    _, selected = load_selection(selection, root, manifest)
    pair = next((p for p in selected if p["pair_id"] == pair_id), None)
    if pair is None or pair.get("status") != "ready":
        raise ValueError("Expected one explicitly reviewed ready pair")
    for key in ("source_unit_id", "building_id", "sequence_id"):
        if not isinstance(pair.get(key), str) or not pair[key].strip():
            raise ValueError(f"Missing prepared {key}")
    if type(pair.get("frame")) is not int or pair["frame"] < 1:
        raise ValueError("Expected a PREVIOUS transition")
    records = manifest.get("source_records")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Expected source_records from prepare")
    matches = [r for r in records if r.get("unit_id") == pair["source_unit_id"]]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous source_unit_id")
    source = matches[0]
    domain, split = ("synthetic", "train") if fixture else ("real", "val")
    expected = dict(domain=domain, split=split, method="rgb_diff", variant="frozen",
                    mode="previous", target="step_event", status="completed",
                    building_id=pair["building_id"], sequence_id=pair["sequence_id"],
                    frame=pair["frame"])
    for key, value in expected.items():
        if (source.get(key) != value or type(source[key]) is not type(value)
                or (key != "status" and pair.get(key, value) != value)):
            raise ValueError(f"Prepared pair disagrees with required source {key}")
    fingerprints.add(safe_path(root, pair["artifact_path"]), pair["artifact_sha256"])
    arrays = load_pair(root, pair)
    meta = {key: source[key] for key in ("domain", "split", "building_id", "sequence_id",
                                         "frame", "mode", "target")}
    meta.update(pair_id=pair_id, source_unit_id=source["unit_id"],
                artifact_sha256=pair["artifact_sha256"], label_source="annotation_set_transition",
                boundary_tolerance=manifest.get("boundary_tolerance"))
    inputs = {k: arrays[k] for k in ("reference", "source", "support", "labels",
                                     "reference_bits", "source_bits")}
    return meta, inputs


def write_local_fixture(root, reference, source):
    """A synthetic gallery selection with independently derived bitset labels."""
    support = np.ones(reference.shape[:2], bool)
    old = np.ones(support.shape, np.uint16)
    new = old.copy()
    old[1, 2] = 0
    new[3:5, 14:16] = 3
    arrays = dict(reference=reference, source=source, support=support,
                  reference_bits=old, source_bits=new,
                  labels=real_gt_metrics.derive_labels(old, new, support, 2))
    for spec in CONDITION_SPECS:
        arrays[spec["id"]] = apply_nuisance(source, support, spec)["rgb"]
    transition = dict(building_id="fixture-local", sequence_id="fixture-local-view", frame=1)
    unit = dict(unit_id="fixture-rgb", domain="synthetic", split="train",
                method="rgb_diff", variant="frozen", mode="previous", target="step_event",
                status="completed", **transition)
    pair = dict(pair_id="local-A", source_unit_id=unit["unit_id"], status="ready",
                artifact_path="pairs/local-A.npz", **transition)
    pair["artifact_sha256"] = atomic_npz(root / pair["artifact_path"], arrays)
    manifest = root / "manifest.json"
    atomic_json(manifest, dict(schema_version=SCHEMA_VERSION, kind="real_robustness_prepared",
                              conditions=list(CONDITIONS), source_records=[unit], pairs=[pair],
                              boundary_tolerance=0, scope="synthetic fixture only"))
    atomic_json(root / "reviewed_selection.json",
                dict(schema_version=SCHEMA_VERSION, kind="real_robustness_selection",
                     reviewed=True, manifest_sha256=sha256(manifest), pair_ids=[pair["pair_id"]]))


# CD-001 uses whole, already aligned transitions, independent of gallery selection.
CONTROL_SHAPE = (32, 48)
CONTROL_SPECS = [
    *[dict(id=f"shift_{dx}", kind="shift_x", dx=dx) for dx in (0, 1, 2, 4, 8)],
    *CONDITION_SPECS,
    dict(id="occlusion", kind="occlusion", rectangle=[.68, .25, .88, .8], color=[62, 68, 58]),
    dict(id="blur", kind="blur", sigma=.8),
    dict(id="jpeg", kind="jpeg", quality=70),
]


def _bit_pair(reference, source, old, new, a, b, small, visible):
    # Derive K independently of geometry. GT never moves with the late image.
    target = real_gt_metrics.derive_labels(old, new, np.ones_like(a), 2)
    return dict(reference=reference, source=source, reference_opaque=a, source_opaque=b,
                reference_bits=old, source_bits=new, target=target, known=target != 255,
                small_change=small, visible=visible)


def diagnostic_pair():
    rgb = np.zeros((8, 12, 3), np.uint8)
    rgb[1, 2] = 127
    source = rgb.copy()
    source[2:4, 6:8] = 255
    source[3, 6] = 0
    source[4, 4] = 255
    old = np.ones(rgb.shape[:2], np.uint16)
    old[1, 2], old[1, 1] = 3, 0
    new = old.copy()
    new[2:4, 6:8] = 3
    a = np.ones(old.shape, bool)
    a[:, -1] = False
    visible = np.ones_like(a)
    visible[2:4, 7:9] = False
    return _bit_pair(rgb, source, old, new, a, np.ones_like(a), old != new, visible)


def synthetic_pairs(seed):
    """A disjoint clean VAL source, two matched TRAIN cases and the D diagnostic."""
    rng = np.random.default_rng(seed)
    for split in ("val", "train"):
        rgb = rng.integers(32, 190, (*CONTROL_SHAPE, 3), dtype=np.uint8)
        rgb[3:6, 4:7] = 210  # Persistent detail in both hypotheses.
        old = np.ones(CONTROL_SHAPE, np.uint16)
        old[3:6, 4:7], old[1, 1] = 3, 0
        a, b = np.ones(CONTROL_SHAPE, bool), np.ones(CONTROL_SHAPE, bool)
        a[:, -1], b[6:8, 5:7] = False, False
        group = "fixture-" + split
        for hypothesis in (("H0",) if split == "val" else ("H0", "H1")):
            state = "paint_patch" if hypothesis == "H1" else "unchanged"
            edit = render_state(rgb, a & b, state)
            source, new = edit["rgb"], old.copy()
            new[edit["edit_mask"]] = 3
            small = np.zeros_like(a)
            if hypothesis == "H1":
                small[10:12, 34:36] = True
                new[small], source[small] = 3, 255
            pair = _bit_pair(rgb, source, old, new, a, b, small, np.ones_like(a))
            if hypothesis == "H1":
                # The long fixture also supplies earlier RGBs. The short one ends
                # with just the two observations, in the same physical group.
                for t in (0, 1):
                    frame = rgb.copy()
                    frame[12:16, 5:9] = 30 + 70 * t
                    pair[f"t{t}"] = frame
            meta = dict(pair_id=f"{group}-{hypothesis}", group_id=group, split=split,
                        cohort="calibration" if split == "val" else "matrix",
                        hypothesis=hypothesis, state_parameters=edit["parameters"])
            yield meta, pair
    yield dict(pair_id="D", group_id="fixture-D", split="train",
               cohort="diagnostic", hypothesis="H1"), diagnostic_pair()


def control_arrays(pair, spec):
    """Change one late observation on the fixed early grid. Only G enters scoring."""
    source = pair["source"]
    joint = pair.get("support")
    if joint is None:
        late_support = pair["source_opaque"]
        support = pair["reference_opaque"] & late_support
        arrays = {key: pair[key] for key in ("reference", "target", "known", "small_change",
                                            "reference_bits", "source_bits")}
    else:
        support = joint
        arrays = {key: pair[key] for key in ("reference", "reference_bits", "source_bits")}
        arrays.update(target=pair["labels"], known=pair["labels"] != 255)
    h, w = support.shape
    if spec["kind"] == "shift_x":
        dx = spec["dx"]
        if type(dx) is not int or not 0 <= dx < w:
            raise ValueError("Expected integer residual shift smaller than width")
        matrix = [[1, 0, dx], [0, 1, 0], [0, 0, 1]]
        sampler = FrameSampler({"source_to_reference": matrix})
        crop = (0, 0, w, h)
        source = sampler.warp(source, crop)
        if joint is None:
            late_support = sampler.support(late_support, crop)
            support = pair["reference_opaque"] & late_support
        else:
            support = joint & sampler.support(joint, crop)
        unoccluded = support
        parameters = dict(spec, residual_source_to_reference=matrix, border="constant_zero")
    else:
        effect = apply_nuisance(source, support, spec)
        source = effect["rgb"]
        unoccluded = effect["true_visibility"]
        parameters = effect["parameters"]
        arrays.update({key: effect[key] for key in ("nuisance_mask", "actual_change_mask", "alpha")})
    arrays.update(source=source, support=support)
    if joint is None:
        visible = arrays["true_visibility"] = pair["visible"] & unoccluded
    else:
        # Only the introduced obstruction is known on a reviewed local pair.
        visible = unoccluded
        arrays["synthetic_occlusion"] = support & ~unoccluded
    eligible = support & visible & arrays["known"]
    arrays["labels"] = np.where(eligible, arrays["target"], 255).astype(np.uint8)
    if joint is None:
        arrays.update(reference_opaque=pair["reference_opaque"], source_opaque=late_support)
    return arrays, parameters


def array_sha256(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def history_inputs(observations, last_pair, as_of):
    """Select available RGB IDs only. The final ordered pair is fixed by the caller."""
    last_pair = list(last_pair)
    by_id = {row["observation_id"]: row for row in observations}
    if len(by_id) != len(observations) or len(last_pair) != 2 or not set(last_pair) <= by_id.keys():
        raise ValueError("Missing or duplicate observation ID")
    for field in ("group_id", "view_id", "split"):
        if len({row.get(field) for row in observations}) != 1:
            raise ValueError("Mixed history identities: " + field)
    early, late = (by_id[key] for key in last_pair)

    def available(row):
        return (row.get("observed_at") is not None and row.get("available_at") is not None
                and row["observed_at"] <= as_of and row["available_at"] <= as_of)

    if not available(early) or not available(late) or early["observed_at"] >= late["observed_at"]:
        raise ValueError("Last pair is out of order or unavailable")
    past = sorted((row for row in observations if available(row)
                   and row["observed_at"] < early["observed_at"]), key=lambda row: row["observed_at"])
    if len({row["observed_at"] for row in past}) != len(past):
        raise ValueError("Ambiguous past dates")
    ids = [row["observation_id"] for row in past]
    variants = {"pair": list(last_pair)}
    if ids:
        variants.update(chronological=ids + last_pair, repeat=[last_pair[0]] * len(ids) + last_pair)
        if len(ids) >= 2:
            variants["permuted"] = ids[::-1] + last_pair
            for i in range(len(ids)):
                variants[f"drop_{i}"] = ids[:i] + ids[i + 1:] + last_pair
    return variants


def history_control(meta, pair, clean):
    """Bind all input selections to one transition, without running a temporal model."""
    group = meta["group_id"]
    observations = []
    for t, name in enumerate(("t0", "t1", "reference", "source")):
        if name not in pair:
            continue
        owner = meta["pair_id"] if t == 3 else group
        observations.append(dict(observation_id=f"{owner}-t{t}", observed_at=t, available_at=t,
                                 group_id=group, view_id=meta["view_id"], split=meta["split"],
                                 array=name, image_sha256=array_sha256(pair[name])))
    last_pair = [meta["reference_image_id"], meta["source_image_id"]]
    variants = history_inputs(observations, last_pair, as_of=3)
    return dict(pair_id=meta["pair_id"], group_id=group, split=meta["split"],
                observations=observations, last_pair=last_pair, as_of=3, view_id=meta["view_id"],
                shape_hw=meta["shape_hw"], artifact_path=meta["artifact_path"],
                artifact_sha256=meta["artifact_sha256"],
                geometry_sha256=array_sha256(clean["support"]),
                target_support_sha256=array_sha256(clean["labels"] != 255),
                target_sha256=array_sha256(clean["labels"]),
                status="comparable" if "permuted" in variants else "not_applicable",
                history_at_training="not_applicable", temporal_inference=False,
                inputs=[dict(mode=name, observation_ids=ids,
                             history_at_application=name not in ("pair", "repeat"))
                        for name, ids in variants.items()])


def _control_identity(meta, pair):
    """Use the same observation identities when writing and replaying CD-001."""
    group = meta["group_id"]
    return dict(artifact_path=f"pairs/{meta['pair_id']}.npz", group_unit="synthetic_base",
                view_id=group + "-view", reference_image_id=group + "-t2",
                source_image_id=meta["pair_id"] + "-t3", shape_hw=list(pair["target"].shape),
                observed_at=[2, 3], available_at=[2, 3],
                source_image_sha256={k: array_sha256(pair[k]) for k in ("reference", "source")})


def _control_history(tracks):
    common = [t["pair_id"] for t in tracks if t["status"] == "comparable"]
    return dict(tracks=tracks, total=len(tracks), comparable=len(common),
                short=len(tracks) - len(common), common_pair_ids=common)


def prepare_controls(out, seed, passport, doc, external):
    """Freeze original inputs once, including overlap-free single-grid targets."""
    write_local_fixture(out / "fixture/local", external["reference"], external["source"])
    pairs, cases, tracks = [], [], []
    for meta, pair in synthetic_pairs(seed):
        specs = CONTROL_SPECS[:1]
        if meta["cohort"] == "matrix":
            specs = CONTROL_SPECS
        elif meta["cohort"] == "diagnostic":
            specs = [*specs, dict(id="fully_hidden", kind="occlusion", rectangle=[0, 0, 1, 1])]
        meta.update(_control_identity(meta, pair))
        meta["artifact_sha256"] = atomic_npz(out / meta["artifact_path"], pair)
        pairs.append(meta)
        for spec in specs:
            inputs, parameters = control_arrays(pair, spec)
            if meta["cohort"] == "matrix" and spec["id"] == "shift_0":
                tracks.append(history_control(meta, pair, inputs))
            cases.append((meta, inputs, parameters))
    meta = {k: doc[k] for k in ("pair_id", "group_id", "group_unit", "split", "shape_hw")}
    meta.update(cohort="x1_fixture", hypothesis="H1",
                artifact_sha256=sha256(passport),
                artifact_path=str(passport.relative_to(out)))
    pairs.append(meta)
    # This generated control is unoccluded by construction. A passport alone
    # gives no such guarantee in preflight or single-pair scoring.
    cases.append((meta, dict(external, small_change=external["target"] == 1,
                             true_visibility=np.ones_like(external["support"])),
                  dict(id="original", kind="identity")))
    return pairs, cases, _control_history(tracks)


def _condition_case(meta, pair, spec):
    arrays, parameters = control_arrays(pair, spec)
    case = dict(meta, condition=spec["id"], nuisance_parameters=parameters,
                shape_hw=list(arrays["support"].shape))
    return case, arrays


def _check_pair_inputs(recorded, observed, fingerprints):
    """An unthresholded score-pair must account for exactly the reviewed inputs."""
    if not isinstance(recorded, dict):
        raise ValueError("Invalid score-pair experiment_contract.json inputs")
    extra = recorded.keys() - observed.keys()
    if extra:
        raise ValueError(f"Unexpected score-pair input: {min(extra)}")
    for path, checksum in observed.items():
        if recorded.get(path) != checksum:
            raise ValueError(f"Missing or mismatched score-pair input SHA-256: {path}")
        fingerprints.add(path, checksum)


def layer_cases(config, fingerprints, *, current_run=None):
    """Reconstruct controlled inputs or revalidate one reviewed VAL pair."""
    root = Path(config["baseline_run"])
    fingerprints.add(root / "run.json")
    run = read_json(root / "run.json")
    synthetic = config["substitute"]
    kind = "real_robustness_controls" if synthetic else "real_robustness_pair"
    previous = run["config"]
    full = config.get("all_conditions")
    if full:
        from facade_change.research.common import digest as config_digest

        if run.get("config_sha256") != config_digest(previous):
            raise ValueError(f"Invalid config_sha256 in {root / 'run.json'}")
        if not isinstance(run.get("artifact_sha256"), dict):
            raise ValueError(f"Missing artifact_sha256 index in {root / 'run.json'}")
    if (run["kind"] != kind or run["status"] != "completed"
            or previous["mode"] != config["mode"] or previous.get("fixture_run") is not None):
        raise ValueError("Need completed synthetic controls or a local VAL score-pair, no X1")

    def verified(name):
        path = root / name
        fingerprints.add(path, run["artifact_sha256"][name])
        return read_json(path)

    summary = verified("summary.json")
    if full:
        original = verified("experiment_contract.json")
        if (root.name != run["run_id"] or summary["run_id"] != run["run_id"]
                or summary["mode"] != config["mode"] or summary["status"] != "completed"
                or previous != verified("request.json") or original["config"] != previous
                or run["code_sha256"] != current_run["code_sha256"]
                or original["code_sha256"] != run["code_sha256"]
                or run["environment"] != current_run["environment"]
                or previous["methods"] != ["rgb_diff", "ssim"]):
            raise ValueError("Changed baseline identity, environment, code or request")
    if synthetic:
        if (previous["dataset"] != "CD-001-procedural-v1" or previous["seed"] != 42
                or previous["fpr_target"] != config["fpr_target"]):
            raise ValueError("Expected CD-001 controls with seed 42 and the same FPR budget")
        specs = {s["id"]: s for s in CONTROL_SPECS}
        if full and (previous["conditions"] != CONTROL_SPECS
                     or previous["matrix_shape_hw"] != list(CONTROL_SHAPE)
                     or verified("thresholds.json") != summary["calibration"]):
            raise ValueError("Changed controls or frozen baseline thresholds")
        cases = []
        tracks = []
        for meta, pair in synthetic_pairs(previous["seed"]):
            if meta["cohort"] not in ("calibration", "matrix"):
                continue
            if full:
                pair_id = meta["pair_id"]
                matches = [p for p in original["pairs"] if p.get("pair_id") == pair_id]
                if len(matches) != 1:
                    raise ValueError(f"Missing or duplicate pair_id in contract: {pair_id}")
                source = matches[0]
                identity = _control_identity(meta, pair)
                path = identity["artifact_path"]
                checksum = fingerprints.add(safe_path(root, path), run["artifact_sha256"][path])
                expected = dict(meta, **identity, artifact_sha256=checksum)
                for field, value in expected.items():
                    if source.get(field) != value:
                        raise ValueError(f"Wrong {field} for {pair_id} in experiment_contract.json")
                with np.load(root / path, allow_pickle=False) as saved:
                    if any(not np.array_equal(saved[k], v) for k, v in pair.items()):
                        raise ValueError(f"Synthetic pair differs from its seed: {path}")
                meta.update(building_id=meta["group_id"], seed=previous["seed"],
                            source_artifact_sha256=checksum,
                            support_policy="per_frame_opaque",
                            **{k: identity[k] for k in ("reference_image_id", "source_image_id",
                                                       "view_id")})
            conditions = ["shift_0"] if meta["cohort"] == "calibration" else config["conditions"]
            for condition in conditions:
                if full:
                    cases.append(_condition_case(dict(meta, domain="synthetic"), pair,
                                                 specs[condition]))
                    if meta["cohort"] == "matrix" and condition == "shift_0":
                        tracks.append(history_control(expected, pair, cases[-1][1]))
                else:
                    arrays, _ = control_arrays(pair, specs[condition])
                    cases.append((dict(meta, domain="synthetic", condition=condition), arrays))
        if full:
            history = _control_history(tracks)
            for name, doc in (("experiment_contract.json", original), ("summary.json", summary)):
                if doc.get("history") != history:
                    raise ValueError(f"Synthetic history.tracks mismatch in {name}")
        rows = summary["per_pair"] + summary["diagnostics"]
    else:
        if (previous["pair_id"] != config["pair_id"] or summary["pair"]["split"] != "val"
                or summary["pair"]["domain"] != "real"):
            raise ValueError("Expected the same reviewed real VAL pair. TEST is closed")
        if not full:
            original = verified("experiment_contract.json")
        # Replay only the inputs of score-pair, excluding the surrounding comparison.
        pair_inputs = type(fingerprints)() if full else fingerprints
        meta, arrays = reviewed_pair(previous["prepared"], previous["selection"],
                                     config["pair_id"], pair_inputs)
        if full:
            _check_pair_inputs(original.get("inputs"), pair_inputs.files, fingerprints)
        if (meta != summary["pair"] or any(fingerprints.files.get(path) != value
                                           for path, value in original["inputs"].items())):
            raise ValueError("Prepared pair or selection changed since score-pair")
        if full and (original["pair"] != meta or original["operating_points"]
                     or summary["input_sha256"] != original["input_sha256"]):
            raise ValueError("Expected a verified local pair without operating points")
        meta["source_artifact_sha256"] = meta.pop("artifact_sha256")
        if full:
            meta.update(cohort="local", support_policy="joint_intersection_shifted_joint",
                        natural_visibility="unknown")
            cases = [_condition_case(meta, arrays, spec) for spec in CONTROL_SPECS]
        else:
            cases = [(dict(meta, cohort="local", condition="original"), arrays)]
        rows = summary["per_pair"]
    return cases, rows, run["artifact_sha256"]
