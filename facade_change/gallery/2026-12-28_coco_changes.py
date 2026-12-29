"""Offline review of first-anchor COCO targets. The two RGB files stay in crops/."""
from __future__ import annotations

import base64
from collections import defaultdict
import io
import json
from urllib.parse import quote

import numpy as np
from PIL import Image


def mask_layer(target):
    # Transparent stable pixels let the same lossless layer serve as a mask and two overlays.
    layer = Image.fromarray(np.minimum(target, 2))
    layer.putpalette([20, 50, 59, 255, 88, 59, 151, 167, 183])
    stream = io.BytesIO()
    layer.save(stream, "PNG", bits=2, transparency=0)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def example(event, target, area):
    return dict(id=event["dataset_crop_id"], split=event["split"], building=event["building_id"],
                view=event["view_id"], method=event["alignment_method"], area=area,
                earlier=event["previous_year"], later=event["current_year"],
                before="crops/" + quote(event["reference_rgb"]), after="crops/" + quote(event["source_rgb"]),
                changed=event["changed_pixels"], known=event["known_pixels"], unknown=event["unknown_pixels"],
                classes=event["changed_categories"].split("|") if event["changed_categories"] else [],
                mask=mask_layer(target))


def render(cases, labels):
    # Start with small and typical changes within each stratum. The full set remains accessible.
    groups = defaultdict(list)
    for row in cases:
        groups[row["area"], row["split"]].append(row)
    ordered, overview = [], []
    for label in dict.fromkeys([*labels, *(r["area"] for r in cases)]):
        for split in ("train", "val"):
            group = groups[label, split]
            if not group:
                continue
            group.sort(key=lambda r: (r["changed"] / max(1, r["known"]), r["id"]))
            ordered.extend(group)
            overview.append(group[0]["id"])
            if len(group) > 1:
                others = [r for r in group if r["building"] != group[0]["building"]] or group[1:]
                overview.append(others[len(others) // 2]["id"])
    data = json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    selected = json.dumps(overview, ensure_ascii=False).replace("<", r"\u003c")
    return PAGE.replace("__OVERVIEW__", selected).replace("__CASES__", data)


PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Маски изменений COCO</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f5;color:#142f39;font:15px/1.45 system-ui,sans-serif}
main{max-width:1390px;margin:auto;padding:26px 3vw}h1,h2,p,figure{margin:0}
h1{font-size:clamp(23px,3vw,32px);letter-spacing:-.7px}h2{font-size:20px;overflow-wrap:anywhere}
.row,nav,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.row{justify-content:space-between}
.muted,footer{font-size:14px;color:#49616d}button,select{font:inherit;color:inherit;background:white;
border:1px solid #bcccd1;border-radius:7px;padding:8px 12px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:#087568}button[aria-pressed=true]{color:white;background:#096b63}
button:disabled{opacity:.5;cursor:default}#filters{display:grid;grid-template-columns:1fr 1.4fr 2fr 1.8fr auto;
gap:12px;align-items:end;margin:22px 0}label{font-size:13px;font-weight:600;min-width:0}
select{display:block;width:100%;margin-top:5px;font:15px system-ui}
article,#empty{background:white;border:1px solid #d6e1e3;border-radius:14px;padding:20px}
#position,#fraction{font-variant-numeric:tabular-nums}#position{min-width:82px;text-align:center}
#fraction{font-size:23px;font-weight:700;color:#096b63}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:17px 0}
figcaption{font-size:14px;font-weight:600;margin-bottom:7px}
.tile{position:relative;background:#14323b;overflow:hidden;color:white}
img{display:block;width:100%;image-rendering:pixelated}.overlay{position:absolute;inset:0;opacity:var(--alpha,0)}
.legend{font-size:14px;gap:18px}.legend span:before{content:"";display:inline-block;width:12px;height:12px;
border-radius:3px;margin-right:6px;background:#ff583b}.legend .stable:before{background:#14323b}
.legend .unknown:before{background:#97a7b7}input{vertical-align:middle;accent-color:#096b63;width:135px}
.details{margin-top:16px;border-top:1px solid #dce5e6;padding-top:14px;overflow-wrap:anywhere}
footer,.details p{margin-top:6px}footer{margin-top:15px}#warning{color:#aa351b}
@media(max-width:850px){#filters{grid-template-columns:1fr 1fr}.panels{gap:7px}article{padding:13px}}
@media(max-width:590px){.panels{grid-template-columns:1fr}#filters{grid-template-columns:1fr}}
</style>
<main>
<header class="row"><div><h1>Маски изменений COCO</h1>
<p class="muted">Исходные пары кропов с опорным снимком · TRAIN и VAL</p></div>
<nav><button id="review">Обзор</button><button id="all">Все пары</button></nav></header>
<div id="filters">
<label>Выборка<select id="split"><option value="">Обе</option></select></label>
<label>Доля изменений<select id="area"><option value="">Все диапазоны</option></select></label>
<label>Здание<select id="building"><option value="">Все здания</option></select></label>
<label>Изменившийся класс<select id="category"><option value="">Все классы</option></select></label>
<button id="clear">Сбросить</button></div>
<p id="empty" hidden>Под эти условия не подходит ни одна пара. Измените фильтры.</p>
<article id="pair">
<div class="row"><div><h2 id="title"></h2><p id="subtitle" class="muted"></p></div>
<nav><button id="prev" aria-label="Предыдущая пара">← Назад</button>
<strong id="position" aria-live="polite"></strong><button id="next">Далее →</button></nav></div>
<div class="panels">
<figure><figcaption id="earlier"></figcaption><div class="tile"><img id="before" alt="Опорный кроп">
<img class="overlay" alt=""></div></figure>
<figure><figcaption id="later"></figcaption><div class="tile"><img id="after" alt="Совмещённый кроп">
<img class="overlay" alt=""></div></figure>
<figure><figcaption>Разница разметки · все классы</figcaption><div class="tile">
<img id="mask" alt="Итоговая маска изменений"></div></figure>
</div>
<p id="warning" hidden>Не удалось открыть RGB. Оставьте HTML рядом с исходной папкой crops.</p>
<div class="row"><div class="legend"><span>Изменение</span><span class="stable">Без изменений</span>
<span class="unknown">Неизвестно</span></div>
<label>Наложение на оба снимка <input id="alpha" type="range" min="0" max="100" value="0">
<output id="opacity">0%</output></label></div>
<div class="details"><div class="row"><div><strong id="fraction"></strong><p id="counts" class="muted"></p></div>
<div><strong id="classes"></strong><p class="muted" id="identity"></p></div></div></div>
</article>
<footer>В обзоре до двух примеров на выборку и диапазон. Фильтры ищут по всем парам.
Верхняя граница включена, ноль выделен отдельно. Стрелки ← и → переключают пары.
Различие масок может быть следствием неточного совмещения или разметки. Оно не подтверждает повреждение.</footer>
</main>
<script id="cases" type="application/json">__CASES__</script>
<script>
const el = id => document.getElementById(id);
const cases = JSON.parse(el("cases").textContent), overview = new Set(__OVERVIEW__);
const filters = [...document.querySelectorAll("select")];
let items = [], cursor = 0;
const number = n => n.toLocaleString("ru-RU");
function options(id, values) {
  for (const v of new Set(values)) el(id).add(new Option(id === "split" ? v.toUpperCase() : v, v));
}
options("split", cases.map(r=>r.split).sort());
options("area", cases.map(r=>r.area));
options("building", cases.map(r=>r.building).sort());
options("category", cases.flatMap(r=>r.classes).sort());
el("review").textContent += " · " + number(overview.size);
el("all").textContent += " · " + number(cases.length);
function show(step=0) {
  el("empty").hidden = items.length > 0;
  el("pair").hidden = !items.length;
  if (!items.length) return;
  cursor = (cursor+step+items.length) % items.length;
  const r = items[cursor];
  el("prev").disabled = el("next").disabled = items.length < 2;
  el("position").textContent = number(cursor+1)+" / "+number(items.length);
  el("title").textContent = r.building;
  el("subtitle").textContent = [r.split.toUpperCase(),r.view,r.method].join(" · ");
  el("earlier").textContent = "Опора · "+r.earlier;
  el("later").textContent = "После совмещения · "+r.later;
  el("warning").hidden = true;
  el("before").src = r.before;
  el("after").src = r.after;
  el("mask").src = "data:image/png;base64,"+r.mask;
  document.querySelectorAll(".overlay").forEach(img=>img.src=el("mask").src);
  el("fraction").textContent = r.known ?
    "Изменилось "+(100*r.changed/r.known).toLocaleString("ru-RU",{maximumFractionDigits:4})+"% известных пикселей" :
    "Нет известных пикселей";
  el("counts").textContent = number(r.changed)+" из "+number(r.known)+" · Неизвестно "+number(r.unknown);
  el("classes").textContent = r.classes.join(" · ") || (r.known ? "Различий нет" : "Нет данных для сравнения");
  el("identity").textContent = r.id;
}
function select(short) {
  el("review").setAttribute("aria-pressed", short);
  el("all").setAttribute("aria-pressed", !short);
  items = cases.filter(r=>short ? overview.has(r.id) : filters.every(f=>!f.value ||
    (f.id==="category" ? r.classes.includes(f.value) : r[f.id]===f.value)));
  cursor = 0;
  show();
}
function reset(short) {
  filters.forEach(f=>f.value="");
  select(short);
}
el("before").onerror = el("after").onerror = ()=>el("warning").hidden=false;
el("alpha").oninput = function() {
  el("pair").style.setProperty("--alpha", this.value/100);
  el("opacity").textContent = this.value+"%";
};
el("prev").onclick = ()=>show(-1);
el("next").onclick = ()=>show(1);
el("review").onclick = ()=>reset(true);
el("clear").onclick = el("all").onclick = ()=>reset(false);
filters.forEach(f=>f.onchange=()=>select(false));
document.addEventListener("keydown", e=>{
  if (e.target.matches("input,select") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key==="ArrowLeft") show(-1);
  if (e.key==="ArrowRight") show(1);
});
reset(true);
</script></html>"""
