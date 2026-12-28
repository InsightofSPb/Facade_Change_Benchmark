"""Review whole buildings against local history before freezing a new experiment."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .dataset_setup import _semantic_history, _validate_previous
from .io import read_json, sha256, strict_json_decoder
from .pipeline import require_digest
from .preparation import _building_series, prepare_dataset, validate_partitions
from .semantic_training import audit_semantic_leakage

PARTS = ("train", "val", "test")
SCHEMA = "facade-building-review-v1"
LONG = 8  # distinct years of a single view, as in facades-v4


def prepared_data(path, expected=None):
    """Retain the complete inventory for the split. Only temporal pairs enter alignment."""
    root = path.resolve()
    if root.name == "manifest.json":
        root = root.parent
    split_path = root / "split.json"
    digest = sha256(split_path)
    if expected and digest != expected:
        raise ValueError(f"Unexpected split SHA-256: {digest}")
    split = _validate_previous(split_path)
    manifest = read_json(root / "manifest.json")
    require_digest(split_path, digest, "Reviewed split")
    require_digest(root / "manifest.json", read_json(root / "run.json")["artifact_sha256"]["manifest.json"],
                   "Reviewed manifest")
    if split["split_policy"] != "facades-v4" or manifest["preparation"]["pair_policy"] != "first-anchor":
        raise ValueError("Expected reviewed facades-v4 with first-anchor")
    if audit_semantic_leakage(manifest, split)["status"] != "passed":
        raise ValueError("Building, view, pair or SHA-256 crosses the source split")
    return root, split, manifest


def historical_sources(data, owners):
    """Read candidate assignments only. A crop history may cover very few buildings."""
    sources, issues = [], []
    if not data.is_dir():
        return [], [f"Каталог не найден — {data}"]
    for folder, dirs, names in os.walk(data):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", "node_modules"})
        for name in sorted(n for n in names if n.endswith(("manifest.json", "split.json"))):
            path = Path(folder) / name
            label = str(path.relative_to(data))
            try:
                doc = read_json(path)
                values = defaultdict(set)
                for section in ("images", "views", "pairs", "tracks"):
                    entries = doc.get(section)
                    if not isinstance(entries, list):
                        continue
                    for row in entries:
                        if isinstance(row, dict) and row.get("building_id") and row.get("split") in PARTS:
                            values[row["building_id"]].add(row["split"])
                for source in (doc, doc.get("leakage_check") or {}):
                    if not isinstance(source, dict) or not isinstance(source.get("building_assignments"), dict):
                        continue
                    for building, part in source.get("building_assignments", {}).items():
                        if part in PARTS:
                            values[building].add(part)
                if any(len(parts) != 1 for parts in values.values()):
                    raise ValueError("здание в нескольких частях")
                found = {b: next(iter(parts)) for b, parts in values.items() if b in owners}
                if not found:
                    raise ValueError("нет совпавших building_id")
                changed = sum(owners[b] != p for b, p in found.items())
                sources.append(dict(path=label, kind=doc.get("kind", name), sha256=sha256(path),
                                    assignments=found, changed=changed))
                print(f"data/{label} | buildings {len(found)}/{len(owners)}, differences {changed}")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                issues.append(f"{label} — {exc}")
    return sorted(sources, key=lambda x: (-len(x["assignments"]), x["path"])), issues


def _thumbnail(row, root):
    path = root / row["image_path"]
    require_digest(path, row["sha256"], "Review photograph")
    with Image.open(path) as image:
        image.thumbnail((560, 360))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=83)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _freeze(path, source, split, data, key, series, payload_path, sources):
    raw = payload_path.read_bytes()
    payload = strict_json_decoder().decode(raw.decode("utf-8-sig"))
    if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in key.items()):
        raise ValueError("Export belongs to another split or manifest")
    assignments = payload.get("assignments")
    old = split["building_assignments"]
    if (not isinstance(assignments, dict) or assignments.keys() != old.keys()
            or any(v not in PARTS or (b not in series and v != old[b]) for b, v in assignments.items())):
        raise ValueError("Expected one assignment per original building, retaining absent historical owners")
    hard = payload.get("hard", [])
    if not isinstance(hard, list) or not all(isinstance(b, str) and b in series for b in hard):
        raise ValueError("Unknown building marked hard")
    if set(assignments[b] for b in series) != set(PARTS):
        raise ValueError("TRAIN, VAL and TEST must contain reviewed buildings")
    long_owners = {assignments[b] for b, info in series.items() if info["max_distinct_years_per_view"] >= LONG}
    if not {"train", "test"} <= long_owners:
        raise ValueError(f"Keep a view with {LONG}+ distinct years in both TRAIN and TEST")
    if not {"train", "val"} <= {assignments[b] for b in hard}:
        raise ValueError("Mark difficult buildings in both TRAIN and VAL after visual inspection")
    prior = payload.get("compared_with")
    if prior is not None and not any(prior == dict(path=s["path"], sha256=s["sha256"]) for s in sources):
        raise ValueError("Historical reference changed. Refresh the split review.")
    changed = {b: [old[b], p] for b, p in assignments.items() if p != old[b]}
    history = _semantic_history(source / "split.json")
    # New experiment only. Never rewrite the old training history or reassign unknown TRAIN bytes.
    for row in history:
        if row.get("building_id") in changed:
            row["split"] = assignments[row["building_id"]]
    review = dict(key, assignments=assignments, hard=sorted(set(hard)), changes=changed, compared_with=prior,
                  semantic_history=history, review_sha256=sha256(payload_path))
    if raw != payload_path.read_bytes():
        raise ValueError("Split review changed while reading")
    if path.exists():
        _validate_previous(path / "split.json")
        record = read_json(path / "run.json")
        name = record["config"].get("partition_review_file")
        if (not name or sha256(path / name) != record["artifact_sha256"].get(name)
                or read_json(path / name) != review):
            raise ValueError(f"Different split already frozen in {path}. Original left intact.")
    else:
        crop, fractions = split["crop_geometry"], split["fractions"]
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            stage = Path(temp) / "prepared"
            frozen = prepare_dataset(source / "manifest.json", stage, split_mode="reviewed",
                                     split_policy="facades-v4", balance_unit="buildings",
                                     seed=split["seed"], val_fraction=fractions["val"], test_fraction=fractions["test"],
                                     crop_size=crop["crop_size"], crop_stride=crop["crop_stride"],
                                     reviewed_partition=review)
            if Counter(r["pair_id"] for r in frozen["pairs"]) != Counter(r["pair_id"] for r in data["pairs"]):
                raise ValueError("Temporal pair membership changed during split review")
            if audit_semantic_leakage(frozen, {"historical_cohort": history})["status"] != "passed":
                raise ValueError("Reassignment conflicts with an existing image, view or auxiliary TRAIN owner")
            _validate_previous(stage / "split.json")
            require_digest(source / "split.json", key["split_sha256"], "Original partition")
            stage.rename(path)
    print(f"Frozen: {path / 'split.json'} | SHA-256 {sha256(path / 'split.json')}")
    print(f"Buildings {dict(Counter(assignments[b] for b in series))}, changed {changed}")
    if changed:
        print("New experiment. Retrain models exposed to any reassigned holdout before evaluation.")


def inspect_split(args):
    source, split, data = prepared_data(args.inspect_split, args.expect_split_sha256)
    base = args.workspace.resolve()
    if not base.is_dir():
        raise ValueError(f"Unknown workspace: {base}")
    full = base / "pipeline_full"
    for parent in (base / "pipeline_full_tests", full):
        for name in ("alignment", "crops", "segmentation", "change_detection", "rag"):
            (parent / name).mkdir(parents=True, exist_ok=True)
    owners = split["building_assignments"]
    key = dict(schema=SCHEMA, manifest_sha256=sha256(source / "manifest.json"), split_sha256=sha256(source / "split.json"))
    rows = [r for r in data["images"] if r["split"] in PARTS]
    validate_partitions(rows, allow_missing_views=True)
    series = _building_series(rows)
    sources, issues = historical_sources(base / "data", owners)
    print(f"{len(data['images'])} photos, {len(data['pairs'])} pairs, {len(series)} buildings. "
          f"{len(sources)} comparable manifests, {len(issues)} other files or errors.")
    if args.freeze_split:
        _freeze(full / "prepared", source, split, data, key, series, args.freeze_split, sources)
        return 0
    pairs = Counter(p["building_id"] for p in data["pairs"])
    groups = {b: dict(years=item["max_distinct_years_per_view"], pairs=pairs[b], photos=[])
              for b, item in series.items()}
    unassigned, missing = [], []
    for r in tqdm(data["images"], desc="Split review", unit="photo"):
        photo = dict(name=r["file_name"], year=r.get("year"), view=r.get("view_id"))
        try:
            if r.get("image_status") == "ready" and r.get("image_path") and r.get("sha256"):
                photo["thumb"] = _thumbnail(r, source)
        except (OSError, ValueError, RuntimeError) as exc:
            missing.append(f"{r['file_name']} — {exc}")
        (groups[r["building_id"]]["photos"] if r["split"] in PARTS else unassigned).append(photo)
    targets = " / ".join(f"{split['fractions'][part]:.0%}" for part in PARTS)
    context = dict(key=key, owners=owners, groups=groups, long=LONG, sources=sources, targets=targets,
                   others=unassigned, issues=issues + missing)
    pages = list(full.glob("*-split-review.html"))
    if len(pages) > 1:
        raise ValueError("Multiple split review pages in pipeline_full")
    page = pages[0] if pages else full / f"{date.today()}-split-review.html"
    if page.is_symlink() or (page.exists() and not page.read_bytes()[:150].startswith(b'<!doctype html><!-- facade-split -->')):
        raise ValueError(f"Unrelated file at {page}")
    temp = page.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        stream.write(HTML.replace("__DATA__", json.dumps(context, ensure_ascii=True).replace("<", "\\u003c")))
    temp.replace(page)
    print(f"Split review: {page}")
    return 0


HTML = r"""<!doctype html><!-- facade-split --><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Фасады · Проверка разбивки</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#172e3b;font:15px/1.45 system-ui,sans-serif}
main{max-width:1640px;margin:auto;padding:18px 26px}h1{font-size:26px;margin:6px 0}p{margin:6px 0}
#bar{position:sticky;top:0;background:#f3f5f6;z-index:2;padding:10px 0;box-shadow:0 2px #cbd6da}
#stats,.tools{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#stats div{padding:9px 14px;flex:1;background:#173846;border-radius:8px;color:#fff;min-width:245px}
#stats b{font-size:17px;color:#93efe0}#stats small{display:block;color:#dae6ea}
.tools{margin:10px 0}input,select,button{font:inherit;color:inherit}
input,select,button{border:1px solid #aebfc6;border-radius:6px;background:white;padding:7px}
button,select,label{cursor:pointer}button:hover{border-color:#008671}
#export{margin-left:auto;background:#006853;color:white;border:0;padding:9px 16px;font-weight:650}
#export:disabled{background:#657780}#info{font-size:14px;color:#88420d}#history{max-width:72vw}
article{margin:14px 0;border-radius:9px;background:white;box-shadow:0 1px 3px #162c3915;padding:14px}
article.changed{box-shadow:inset 4px 0 #d99539}h2{font-size:17px;margin:0}article .tools{margin:0 0 8px}
.tag{color:#006853;font-weight:600}small{font-size:13px;color:#475f6d}
details{margin-top:8px}summary{cursor:pointer}section{display:flex;flex-wrap:wrap;gap:7px}
figure{margin:0;width:150px}figure button{padding:0;border:none;width:100%;background:#eef1f1}
img{display:block;width:100%;object-fit:contain;height:109px}
figcaption{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:12px}
dialog{max-width:85vw;border:0;border-radius:10px}dialog img{width:auto;height:auto;max-height:70vh;max-width:78vw}
#files{white-space:pre-wrap;overflow-wrap:anywhere}#notice{color:#913c12}input[type=checkbox]{accent-color:#006853}
</style><main><h1>Проверка разбивки по зданиям</h1>
<p>Все ракурсы и даты здания переходят вместе. Ориентир по числу зданий в TRAIN, VAL и TEST — <span id="targets"></span>.</p>
<p>Отметьте сложные случаи по снимкам, например сильную смену ракурса, перекрытия и разницу освещения.
Длина серии считается по разным годам одного ракурса.</p>
<div class="tools"><select id="history" aria-label="С чем сравнить"></select>
<button id="apply">Перенести совпадения</button><button id="reset">Вернуть исходную разбивку</button></div>
<small id="source"></small><details id="details"><summary id="errors"></summary><div id="files"></div></details>
<div id="bar"><div id="stats"></div><div class="tools">
<input type="search" id="search" placeholder="Здание, ракурс или файл" aria-label="Поиск">
<select id="part" aria-label="Раздел"><option value="">Все части</option><option>train</option><option>val</option><option>test</option></select>
<select id="filter" aria-label="Показать"><option value="">Все здания</option><option value="long">Длинные серии</option>
<option value="hard">Сложные</option><option value="edited">Изменённые</option>
<option value="diff">Расхождения с архивом</option></select>
<span id="count"></span><button id="export">Скачать итоговую разбивку</button></div>
<div id="info" role="status"></div><small id="notice"></small></div>
<div id="cards"></div><details><summary id="other"></summary><section id="extra"></section></details>
<dialog id="zoom"><img alt=""><p></p><button>Закрыть</button></dialog></main>
<script>
"use strict";
const {key,owners,groups,sources,issues,others,targets,long:minimum}=__DATA__;
const get=id=>document.getElementById(id), parts=["train","val","test"], historyBox=get("history");
const ids=Object.keys(groups).sort((a,b)=>groups[b].years-groups[a].years || a.localeCompare(b));
const nodes=new Map(), storage=key.schema+key.manifest_sha256+key.split_sha256;
let assignments={...owners}, hard=new Set();
function node(parent,tag,txt=""){const el=document.createElement(tag);el.textContent=txt;parent.append(el);return el}
function thumbs(parent,photos){
    for(const p of photos){
        const f=node(parent,"figure"), title=[p.view,p.year,p.name].filter(Boolean).join(" · ");
        if(p.thumb){
            const btn=node(f,"button"), img=node(btn,"img");img.alt=title;img.loading="lazy";
            img.src="data:image/jpeg;base64,"+p.thumb;btn.title=title;
            btn.onclick=()=>{const d=get("zoom");d.querySelector("img").src=img.src;
                d.querySelector("p").textContent=title;d.showModal()};
        } else node(f,"span","Нет превью");
        node(f,"figcaption",(p.year||"—")+" · "+p.name).title=title;
    }
}
get("zoom").querySelector("button").onclick=()=>get("zoom").close();
get("source").textContent="Исходный SHA-256 · "+key.split_sha256;
get("targets").textContent=targets;
get("errors").textContent="Файлы без сопоставления и ошибки чтения · "+issues.length;
get("files").textContent=issues.join("\n");
get("other").textContent="Фото вне проверенной разбивки · "+others.length+" (без временных пар)";
thumbs(get("extra"),others);
historyBox.add(new Option("Сравнить с архивом в data · найдено "+sources.length,""));
sources.forEach((s,i)=>historyBox.add(new Option(s.path+" · совпало "+Object.keys(s.assignments).length+
    " · отличий от исходной "+s.changed,i)));
function current(){return historyBox.value===""?null:sources[Number(historyBox.value)]}
function save(){
    try{localStorage.setItem(storage,JSON.stringify({assignments,hard:[...hard],source:current()?.sha256}))}
    catch{get("notice").textContent="Браузер не сохраняет черновик. Скачайте разбивку перед закрытием."}
}
try{
    const draft=JSON.parse(localStorage.getItem(storage));
    if(draft && ids.every(b=>parts.includes(draft.assignments[b]))){
        for(const b of ids)assignments[b]=draft.assignments[b];
        hard=new Set(draft.hard.filter(b=>ids.includes(b)));
        const idx=sources.findIndex(s=>s.sha256===draft.source);if(idx>=0)historyBox.value=String(idx);
    }
}catch{}
for(const b of ids){
    const g=groups[b], art=node(get("cards"),"article"), line=node(art,"div");line.className="tools";
    node(line,"h2",b);const sel=node(line,"select");sel.setAttribute("aria-label","Раздел "+b);
    parts.forEach(s=>sel.add(new Option(s.toUpperCase(),s)));
    sel.onchange=()=>{assignments[b]=sel.value;save();render()};
    const label=node(line,"label"), box=node(label,"input");box.type="checkbox";label.append(" Сложный случай");
    box.onchange=()=>{if(box.checked)hard.add(b);else hard.delete(b);save();render()};
    const note=node(line,"small");
    node(line,"span","Разных лет"+" · "+g.years+
        "   /   Фото · "+g.photos.length+"   /   Пар · "+g.pairs).className=g.years>=minimum?"tag":"";
    const views=new Map();
    for(const p of g.photos){const v=p.view||"Неизвестный ракурс";if(!views.has(v))views.set(v,[]);views.get(v).push(p)}
    for(const [v,ps] of views){
        node(art,"small",v);thumbs(node(art,"section"),ps.sort((a,b)=>a.year-b.year));
    }
    nodes.set(b,{art,sel,box,note,search:[b,...g.photos.map(p=>p.name+" "+p.view)].join(" ").toLowerCase()});
}
function render(){
    const source=current(),filter=get("filter").value,term=get("search").value.toLowerCase();
    get("apply").disabled=!source;let shown=0,changed=0,exposed=0;
    for(const [b,r] of nodes){
        const to=assignments[b], ref=source?.assignments[b], diff=ref&&ref!==to, edit=owners[b]!==to;
        r.sel.value=to;r.box.checked=hard.has(b);r.art.classList.toggle("changed",edit);
        r.note.textContent="Исходно "+owners[b]+(source?"   /   В архиве "+(ref||"нет данных"):"");
        if(edit)changed++;if(to!=="train"&&(owners[b]==="train"||ref==="train"))exposed++;
        const matches=!filter || (filter==="long"&&groups[b].years>=minimum) || (filter==="hard"&&hard.has(b))
            || (filter==="edited"&&edit) || (filter==="diff"&&diff);
        r.art.hidden=!(matches && (!get("part").value||get("part").value===to)&&r.search.includes(term));
        if(!r.art.hidden)shown++;
    }
    get("count").textContent=shown+" из "+ids.length;get("stats").replaceChildren();
    const warnings=[];
    for(const p of parts){
        const bs=ids.filter(b=>assignments[b]===p), col=node(get("stats"),"div");
        const nlong=bs.filter(b=>groups[b].years>=minimum).length, nhard=bs.filter(b=>hard.has(b)).length;
        node(col,"b",p.toUpperCase()+" · "+bs.length+" зданий · "+Math.round(bs.length/ids.length*100)+"%");
        node(col,"small","Фото "+bs.reduce((s,b)=>s+groups[b].photos.length,0)+"   /   Пар "+
            bs.reduce((s,b)=>s+groups[b].pairs,0)+"   /   "+minimum+"+ лет "+nlong+"   /   Сложных "+nhard);
        if(!bs.length)warnings.push("Пустой "+p);
        if(!nlong&&p!=="val")warnings.push("Нужна серия "+minimum+"+ лет в "+p.toUpperCase());
        if(!nhard&&p!=="test")warnings.push("Отметьте сложный случай в "+p.toUpperCase());
    }
    get("info").textContent=(warnings.length?warnings.join(" · "):"Готово к экспорту")+" · Перенесено зданий "+changed+
        (exposed?" · Из TRAIN в оценку попало "+exposed+". Для этих зданий нужно заново обучить модели.":"");
    get("export").disabled=warnings.length>0;
}
get("reset").onclick=()=>{if(confirm("Сбросить назначения и отметки сложности?")){
    assignments={...owners};hard.clear();save();render()}};
get("apply").onclick=()=>{if(current()&&confirm("Заменить назначения только для совпавших зданий?")){
    for(const b of ids)if(current().assignments[b])assignments[b]=current().assignments[b];save();render()}};
historyBox.onchange=()=>{save();render()};
get("search").oninput=render;get("filter").onchange=render;get("part").onchange=render;
get("export").onclick=()=>{
    const s=current(), compared_with=s?{path:s.path,sha256:s.sha256}:null;
    const json=JSON.stringify({...key,assignments,hard:[...hard],compared_with},null,2);
    const a=document.createElement("a"), today=new Date();today.setMinutes(today.getMinutes()-today.getTimezoneOffset());
    a.download=today.toISOString().slice(0,10)+"-facade-split.json";
    a.href=URL.createObjectURL(new Blob([json],{type:"application/json"}));a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
render();
</script></html>"""
