"""Small offline report for the current CD study."""
from __future__ import annotations

import base64
from collections import defaultdict
import csv
from html import escape
from io import BytesIO

import numpy as np
from PIL import Image

from .io import read_json

PAGE = "2026-12-29-study.html"
STYLE = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Изменения фасадов</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{margin:2rem auto;padding:0 1.2rem;max-width:1280px;background:#f2f6f7;color:#173440;
font:15px/1.5 system-ui}h1{font-size:27px}h2{font-size:20px;margin-top:1.6em}
table{width:100%;border-collapse:collapse;font:13px system-ui;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;padding:.55rem;border-bottom:1px solid #dfe8eb;text-align:right}
td:first-child,th:first-child{text-align:left}th{position:sticky;top:0;background:#163b49;color:white}
section{overflow:auto;max-height:460px}section,article,details{background:white;border-radius:8px;
margin:.7rem 0;padding:.75rem}summary{cursor:pointer;font-weight:600}a{color:#03636e}
figure{margin:0}img{width:100%;display:block}aside{display:grid;grid-template-columns:repeat(7,1fr);gap:5px}
figcaption{font-size:12px}b{color:#006d65}svg{background:white;width:100%;max-width:540px}
@media(max-width:850px){aside{grid-template-columns:repeat(3,1fr)}}</style>"""


def image(rgb):
    stream = BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def example(text, a, b, late, valid, labels, first, last):
    frames = [a, b, late, np.repeat(valid[:, :, None], 3, 2).astype(np.uint8)*255]
    for values in (labels, first, last):
        frame = np.full(a.shape, 107, np.uint8)
        x = np.clip(values.astype(float), 0, 1)[:, None]
        frame[valid] = np.array([18, 50, 61]) * (1-x) + np.array([255, 91, 63]) * x
        frames.append(frame)
    titles = ["Предыдущий", "Исходный", "Вмешательство", "Общая область", "Разность COCO / H0",
              "Карта до", "Карта после"]
    body = "".join(f'<figure><img src="{image(rgb)}"><figcaption>{title}</figcaption></figure>'
                   for rgb, title in zip(frames, titles))
    return f"<article><p>{escape(text)}</p><aside>{body}</aside></article>"


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5f}"
    return escape(str(value))


def table(rows, fields):
    if not rows:
        return "<p>Нет применимых наблюдений.</p>"
    title = "".join(f"<th>{fmt(k)}</th>" for k in fields)
    body = "".join("<tr>" + "".join(f"<td>{fmt(row.get(k))}</td>" for k in fields) + "</tr>" for row in rows)
    return f"<section><table><thead><tr>{title}</tr></thead><tbody>{body}</tbody></table></section>"


def class_table(rows, unit):
    """Keep the native SAM decisions next to one another on the same positive support."""
    focus = ("anychange", "gescf")
    methods = {r["method"] for r in rows}
    classes = defaultdict(list)
    for row in rows:
        if row["building"] == "ALL":
            classes[row["category"]].append(row)
    body = ["<h3>Локализация изменений по классам COCO</h3>",
            "<p>Класс задаёт разметка. Положительные пиксели — изменения этого класса. "
            "Ложные срабатывания считаются на общей стабильной области. Изменения только других "
            "классов и неизвестные пиксели исключены. При пересечении каждый изменившийся класс "
            "учитывается отдельно. Это оценка локализации по разности COCO, без распознавания типа дефекта.</p>",
            f"<p>Для F1, IoU, Precision и Recall учитываются {unit} с изменением класса. "
            "FPR учитывает стабильные пиксели по всей выборке и одинаков для классов одного метода. "
            "Прочерк означает отсутствие данных для метрики.</p>"]
    missing = [m for m in focus if m not in methods]
    if missing:
        body.append("<p>В этом запуске нет результата для " + ", ".join(missing) + ".</p>")
    if methods.intersection(focus):
        comparison = []
        for category, group in classes.items():
            native = {r["method"]: r for r in group if r["method"] in focus}
            row = {"Класс": category, "Зданий с изм.": group[0]["positive_buildings"],
                   "Изм. px": group[0]["positive_pixels"]}
            for name, title in zip(focus, ("AnyChange", "GeSCF")):
                if name in native:
                    row[title + " Recall"] = native[name]["recall"]
                    row[title + " F1"] = native[name]["f1"]
            comparison.append(row)
        body.append(table(comparison, list(comparison[0])))
    for category, group in classes.items():
        first = group[0]
        caption = (f'{escape(category)} · зданий с изменениями {first["positive_buildings"]}'
                   f' · изменилось {first["positive_pixels"]:,} px')
        body.append(f"<details><summary>{caption}</summary>" + table(group, (
            "method", "positive_units", "positive_pixels", "stable_pixels", "recall", "f1",
            "iou", "precision", "fpr", "tp", "fn", "fp", "tn")) + "</details>")
    return "".join(body)


def preview(source, inputs):
    from .crop_benchmark import ExportCrops
    from .scorers import make_scorer

    data = ExportCrops(source / "crops", source / "cd/training/targets", ["val"], 1)
    case = data.cases[0]
    a, b, support, gt, _ = data.inputs(case)
    late, shifted, visible = inputs.transform(b, support, "shift_4")
    mask = support & visible & (gt != 255)
    if not mask.any():
        raise ValueError("У первой пары VAL нет общей области")
    score = make_scorer("rgb_diff", device="cpu")
    x, y = score(a, b, support)[mask], score(a, late, shifted)[mask]
    text = f'{case["building_id"]} · {case["case_id"]} · VAL · +4 px'
    page = [STYLE, "<h1>Проверка сдвига на реальной паре</h1>",
            example(text, a, b, late, mask, gt[mask], x, y),
            f"<p>Общая область <b>{mask.sum():,}</b> из {(gt != 255).sum():,} известных пикселей. "
            f"Средний RGB-DIFF <b>{x.mean():.5f} → {y.mean():.5f}</b>. Доля изменений COCO "
            f"{(gt[mask] == 1).mean():.2%}. Серым показаны исключённые пиксели.</p>",
            "<p>Сдвигается поздний снимок. Разметка остаётся на сетке опорного кадра. Порог не подбирается.</p>"]
    path = source / "cd/2026-12-29-preview.html"
    path.write_text("".join(page), encoding="utf-8")
    print(text, "· общих пикселей", int(mask.sum()), "· RGB-DIFF", float(x.mean()), "→", float(y.mean()))
    print(path)
    return 0


def curve(rows, trial, key):
    lines = defaultdict(dict)
    for r in rows:
        if r["trial"] == trial and r["condition"].startswith("shift_") and r[key] is not None:
            method = r["method"]
            lines[method][0] = r["clean_" + key]
            lines[method][int(r["condition"].split("_")[1])] = r[key]
    if not lines:
        return ""
    top = max([v for line in lines.values() for v in line.values() if v is not None] + [.01]) * 1.05
    out = [f'<svg viewBox="0 0 530 {235 + 19*len(lines)}" font-family="system-ui" font-size="12">'
           f'<text x="12" y="16">{trial} · {key.upper()} по величине сдвига, px</text>']
    for i in range(5):
        y = 193-i*39
        out.append(f'<path d="M56 {y}h454" stroke="#d7e3e7"/><text x="8" y="{y+3}">{top*i/4:.3f}</text>')
    for x in (0, 1, 2, 4, 8):
        out.append(f'<text x="{56+x*56}" y="211">{x}</text>')
    for i, (name, points) in enumerate(lines.items()):
        color = f"hsl({(i*137+178)%360},70%,36%)"
        coords = " ".join(f"{56+x*56},{193-156*v/top}" for x, v in sorted(points.items()) if v is not None)
        out.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2" fill="none"/>'
                   f'<text x="58" y="{232+19*i}" fill="{color}">{escape(name)}</text>')
    return "".join(out) + "</svg>"


def render(root, selection, costs):
    rows, area, examples = [], [], []
    notes = list(selection["notes"])
    for key in ("robust", "past"):
        path = root / f"2026-12-29-{key}.json"
        if path.is_file():
            info = read_json(path)
            rows.extend(info["results"])
            area.extend(info["coverage"])
            examples.extend(info["examples"])
            notes.extend(info.get("notes", []))
    saved_cost = root / "2026-12-29-cost.csv"
    stages = {r["stage"] for r in costs}
    if saved_cost.exists():
        with saved_cost.open(encoding="utf-8-sig") as file:
            costs.extend(row for row in csv.DictReader(file) if row["stage"] not in stages)
    mean = [r for r in rows if r["building"] == "ALL"]
    by_id = {(r["trial"], r["condition"], r["method"], r["building"]): r for r in rows}
    contrast = []
    for row in rows:
        if row["method"] != "convgru":
            continue
        control = by_id.get((row["trial"], row["condition"], "convgru-last", row["building"]))
        if not control:
            continue
        item = {k: row[k] for k in ("trial", "condition", "building")}
        for key in ("f1", "fpr", "recall"):
            x, y = row["delta_" + key], control["delta_" + key]
            item.update({key: row[key], "last_" + key: control[key], "delta_" + key: x,
                         "delta_last_" + key: y, "difference_" + key: None if None in (x, y) else x-y})
        contrast.append(item)
    for row in mean:
        key = "delta_fpr" if row["trial"] in ("H0", "stable") else "delta_f1"
        values = [other[key] for other in rows if other["building"] != "ALL" and other[key] is not None
                  and all(row[m] == other[m] for m in ("trial", "condition", "method"))]
        direction = -1 if key == "delta_fpr" else 1
        row.update(improved=sum(v*direction > 0 for v in values), worse=sum(v*direction < 0 for v in values))
    page = [STYLE, f"<h1>Изменения фасадов · {selection['part'].upper()}</h1>",
            "<p>Последняя пара на каждом участке с историей от трёх дат. Перекрытия объединены "
            "до порога, каждое здание имеет одинаковый вес. Цель H1 получена из COCO. "
            "H0 повторяет предыдущий снимок. Stable означает нулевую разность разметки.</p>"]
    classes = selection.get("class_results", [])
    for title, records in (("ranking", selection["ranking"]), ("classes", classes),
                           ("results", rows), ("coverage", area),
                           ("cost", costs), ("convgru", contrast)):
        if not records:
            continue
        filename = f"2026-12-29-{title}.csv"
        with (root / filename).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader()
            writer.writerows(records)
        page.append(f'<a href="{filename}">{title}.csv</a>　')
    page.append("<h2>Выбор по чистому VAL</h2><p>" + " · ".join(
        f"{k} <b>{escape(v)}</b>" for k, v in selection["winners"].items()) + "</p>")
    page.append("<p>При равенстве F1 выбирается меньший FPR, затем ID. "
                "AP рассчитывается по 2049 градациям только для непрерывных карт. "
                "Для AnyChange и GeSCF порог 0,5 в CSV лишь считывает готовую маску 0/1. "
                "Прочерк означает, что метрика не определена.</p>")
    page.append("<p>" + " · ".join(f"{escape(k)} {v}" for k, v in selection["coverage"].items()) + "</p>")
    page.extend("<p>" + escape(note) + "</p>" for note in dict.fromkeys(notes))
    ranking = sorted([r for r in selection["ranking"] if r["building"] == "ALL"],
                     key=lambda r: (r["group"], -(r["f1"] or 0), r["method"]))
    ranking = [dict(r, threshold="маска") if r["method"] in {"anychange", "gescf"} else r for r in ranking]
    page.append(table(ranking, ("group", "method", "threshold", "pairs", "known_pixels", "f1", "recall",
                                "fpr", "ap_binned")))
    if classes:
        page.append(class_table(classes, "здания"))
    if area:
        page.append("<h2>Устойчивость и история</h2>")
        page.extend(curve(mean, trial, key) for trial, key in (("H1", "f1"), ("H0", "fpr"), ("H1", "fpr")))
        page.append("<p>Нулевая точка каждой кривой рассчитана на общей области всех сдвигов. "
                    "Для остальных помех исходный результат пересчитан на видимой области соответствующей пары. "
                    "Alarm — доля переходов хотя бы с одним ложным пикселем. Δ = после − до.</p>")
    for trial in ("H0", "H1", "stable", "history", "past", "sources", "size"):
        section = [r for r in mean if r["trial"] == trial]
        if section:
            page.append(f"<details><summary>{trial} · {len(section)}</summary>")
            if trial == "size":
                page.append(f"<p>Площадь изменений за переход, px. Границы терцилей TRAIN {selection['size']['cuts']}.</p>")
            page.append(table(section, ("condition", "method", "pairs", "clean_f1", "f1", "delta_f1",
                                         "recall", "delta_recall", "clean_fpr", "fpr", "delta_fpr",
                                         "alarm", "ap_binned", "improved", "worse", "not_applicable_crops")))
            page.append("</details>")
    if contrast:
        page.append("<details><summary>ConvGRU и ConvGRU-Last</summary>" + table(
            [r for r in contrast if r["building"] == "ALL"], list(contrast[0])) + "</details>")
    if area:
        page.append("<details><summary>Покрытие и потери площади</summary>" + table(area, list(area[0])) + "</details>")
    page.append("<details><summary>Затраты · секунды, пик памяти PyTorch в GiB</summary>"
                "<p>Для объединения указано время обработки готовых карт. Для группы пространственных моделей "
                "замер включает общий расчёт изменённых признаков. Попадания в кэш указаны отдельно.</p>" +
                table(costs, ("stage", "method", "calls", "hit", "resumed", "load_s", "s_per_event", "peak_gib"))
                + "</details>")
    if examples:
        page.append("<h2>Примеры</h2><p>Показан фрагмент карты. Метрика относится ко всему переходу. "
                    "Для вмешательств в прошлое оба последних снимка сохраняются.</p>")
        page.extend(examples)
    path = root / PAGE
    path.write_text("".join(page) + "</html>", encoding="utf-8")
    print("Отчёт", path)
