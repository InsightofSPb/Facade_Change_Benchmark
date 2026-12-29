"""Standalone, offline history threshold report. RGB files stay in the crop cache."""
from __future__ import annotations

import json


def render(payload):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", data.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Пороги изменений · Истории фасадов</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#16333e;background:#f1f5f5;font:15px/1.45 system-ui,sans-serif}
main{width:min(1370px,96%);margin:26px auto 50px}h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(23px,3vw,32px)}
h2{font-size:20px}h3{font-size:16px}small,.hint,figcaption{font-size:13px;color:#49616d}
.row,nav,.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.row{justify-content:space-between}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:14px 0}
.card{background:white;border:1px solid #d5e0e1;border-radius:12px;padding:17px}
.comparison{margin:0 0 14px;display:grid;grid-template-columns:1fr 2fr;gap:22px;align-items:center}
.comparison[hidden]{display:none}.comparison>div{min-width:0}
button,select{background:white;color:inherit;font:inherit;border:1px solid #b1c6cb;border-radius:7px;
padding:8px 11px;cursor:pointer;max-width:100%}button:disabled{opacity:.5;cursor:default}
button:hover,select:hover{border-color:#087568}button[aria-pressed=true]{color:white;background:#096b63}
a{color:#05695e}label{font-size:13px;font-weight:600;min-width:0}select{font-size:14px;font-weight:400}
header{margin-bottom:16px}.controls{position:sticky;z-index:5;top:0;padding:12px 0;background:#f1f5f5}
.stat{font-size:24px;color:#096b63;letter-spacing:-.4px;font-weight:700;margin:5px 0;font-variant-numeric:tabular-nums}
svg{display:block;width:100%;margin-top:12px;overflow:visible}svg text{font:12px system-ui;fill:#536971}
.legend{font-size:13px;margin:8px 0 0}.legend span:before{content:'';display:inline-block;width:10px;height:10px;
margin-right:5px;border-radius:3px;background:var(--swatch)}.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap;margin:10px 0}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #e1eaec}th:first-child,td:first-child{text-align:left}
th{color:#4b6069;font-size:13px}tr.active{background:#e4f5ef;font-weight:600}td button{font:inherit;
background:transparent;color:#05695e;border:none;padding:0;text-decoration:underline;text-underline-offset:3px}
#filters{display:grid;grid-template-columns:1fr 1.8fr 1.5fr 1.2fr 1.8fr auto;gap:10px;align-items:end;margin:16px 0}
#filters select{display:block;width:100%;margin-top:4px}#cases{margin-top:18px;scroll-margin-top:100px}
.photos{grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
.photos .legend{font-size:12px;gap:3px 9px;overflow-wrap:anywhere}
#review,#printBand{font-size:14px;color:#05695e;background:#eef8f7;border-color:#94bdb9}
#changes{margin:0 0 10px;font-size:14px;overflow-wrap:anywhere}
.photo{position:relative;background:#14323b;aspect-ratio:1;overflow:hidden;border-radius:7px;margin:6px 0}
.photo img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;image-rendering:pixelated}
.photo .layer{opacity:var(--opacity,0)}.photo.bad:after{content:'Не найден RGB-кроп';position:absolute;top:40%;
width:100%;background:#862f25;color:white;text-align:center;padding:8px 0}
figcaption{min-height:32px;display:flex;align-items:center;gap:8px}figcaption select{padding:3px 6px}
#description,#meta{overflow-wrap:anywhere}input{accent-color:#096b63;vertical-align:middle}
#decision{background:#eef6f5;padding:10px 12px;border-radius:7px;font-variant-numeric:tabular-nums}
.miss{color:#ac381a}.hit{color:#076153}
footer{padding:16px 0}details{margin-top:12px}summary{cursor:pointer;color:#06665d;font-weight:600}
@media(max-width:950px){.charts,.photos{grid-template-columns:1fr 1fr}#filters{grid-template-columns:repeat(3,1fr)}
.controls{position:static}.comparison{grid-template-columns:1fr}}@media(max-width:680px){.grid{grid-template-columns:1fr}#filters{grid-template-columns:1fr 1fr}
nav{gap:5px}button{padding:6px 8px}.card{padding:12px}}
#paper{display:none}
@media print{
  body.printing{background:white;color:#142e38;font:9pt/1.3 system-ui,sans-serif;
    -webkit-print-color-adjust:exact;print-color-adjust:exact}
  .printing main{display:none}.printing #paper{display:block}
  #paper article{break-inside:avoid;padding:2mm 0;border-bottom:1px solid #aac2c6}
  #paper .strip{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:2mm;margin:1mm 0}
  #paper img{width:100%;display:block;margin:1mm 0}
  #paper .map{background:#14323b}
}
</style></head>
<body><main>
<header class="row"><div><h1>Порог изменения участка фасада</h1>
<p>Истории наблюдений · TRAIN и VAL · один пример на переход между годами внутри участка</p></div>
<nav id="links"></nav></header>
<p class="hint">Метка 1 присваивается, если доля изменившихся пикселей среди известных достигает порога.
Серые пиксели исключены. Исходные метки взяты из сохранённого запуска.</p>
<div class="row controls"><nav id="rules" aria-label="Порог площади"></nav><div class="row">
<label id="scenarioLabel">Сценарий <select id="scenario"></select></label>
<label>Классификатор <select id="model"></select></label><a href="#cases">К галерее ↓</a></div></div>
<p id="method" class="hint"></p>
<div class="grid" id="stats"></div>
<div class="grid charts">
<div class="card"><h3>Доля событий с меткой 1</h3><div id="balance"></div></div>
<div class="card"><h3>Ранжирование · VAL</h3><div id="ranking"></div></div>
<div class="card"><h3>Решения модели · VAL</h3><div id="errors"></div></div>
</div>
<section class="card comparison" id="comparison" hidden>
<div><label>Сравнить на VAL <select id="measure">
<option value="recall">Recall</option><option value="actual_fpr">FPR</option><option value="f1">F1</option>
<option value="building_weighted_ap">AP для 1</option><option value="negative_ap">AP для 0</option>
<option value="roc_auc">ROC-AUC</option></select></label><div id="variants"></div></div>
<div><h2 id="comparisonTitle"></h2>
<div class="scroll"><table><thead><tr><th>Сценарий</th><th>Порог</th><th>AP для 1</th><th>AP для 0</th>
<th>ROC-AUC</th><th>F1</th><th>Recall</th><th>FPR</th><th>FP</th><th>FN</th></tr></thead>
<tbody id="comparisonRows"></tbody></table></div>
<p class="hint">Калибровка меняет порог решения. Ранжирование остаётся прежним, поэтому кривые AP и ROC-AUC
для первых двух сценариев совпадают. Исходная точка общая для всех трёх сценариев.</p>
<p class="hint" id="budget"></p></div></section>
<section class="card">
<div class="row"><h2 id="caption"></h2><p id="baseline" class="hint"></p></div>
<p class="hint">Каждое здание имеет одинаковый вес. FP и FN приведены в событиях.
При смене метки старое ограничение FPR может нарушаться. Прочерк означает, что показатель не определён.</p>
<div class="scroll"><table><thead><tr><th>Модель</th><th>Порог модели</th><th>AP для 1</th><th>AP для 0</th>
<th>ROC-AUC</th><th>F1</th><th>Recall</th><th>FPR</th><th>FP</th><th>FN</th><th>Было FN → 0</th></tr></thead>
<tbody id="metrics"></tbody></table></div>
<p class="hint">Нажмите на модель, чтобы обновить графики и галерею. Последний столбец показывает исходные пропуски,
у которых метка стала 0. Этот столбец всегда относится к исходному прогнозу.</p>
<details><summary>Числа для всех порогов выбранной модели</summary>
<div class="scroll"><table><thead><tr><th>Порог</th><th>TRAIN · 1 / 0</th><th>VAL · 1 / 0</th>
<th>AP для 1</th><th>AP для 0</th><th>ROC-AUC</th><th>F1</th><th>Recall</th><th>FPR</th>
<th>FP</th><th>FN</th></tr></thead><tbody id="allRules"></tbody></table></div></details>
</section>
<section class="card" id="cases"><div class="row"><h2>Проверка по снимкам</h2>
<nav><button id="review">Проверить VAL · 3% ≤ доля &lt; 5%</button>
<button id="printBand" title="Все события VAL от 3% до 5%, без прогнозов моделей">Печать / PDF · VAL 3–5%</button></nav></div>
<p class="hint">Фильтры действуют только на галерею. Переключайте пороги 3% и 5%, чтобы сравнить решения на одном событии.</p>
<div id="filters">
<label>Выборка<select id="split"><option value="">Обе</option><option value="train">TRAIN</option>
<option value="val" selected>VAL</option></select></label>
<label>Здание<select id="building"><option value="">Все здания</option></select></label>
<label>Изменившийся класс<select id="category"><option value="">Все классы</option></select></label>
<label>Площадь<select id="area"><option value="">Все доли</option></select></label>
<label>События<select id="subset"><option value="">Все события</option><option value="flip">Сменилась метка</option>
<option value="above">Метка 1</option><option value="below">Метка 0</option>
<option value="fp">VAL · ложные тревоги (FP)</option><option value="fn">VAL · пропуски (FN)</option>
<option value="lost">VAL · прежние FN стали 0</option></select></label><button id="reset">Сбросить</button>
</div>
<div class="row"><div><h3 id="description"></h3><p id="meta" class="hint"></p></div>
<nav><button id="back">← Назад</button><span id="counter"></span><button id="next">Далее →</button></nav></div>
<div id="example">
<div class="grid photos">
<figure><figcaption><span id="from"></span><select id="old" aria-label="Предыдущий кадр"></select></figcaption>
<div class="photo"><img alt="Предыдущий год" id="before"><img alt="" class="layer"></div></figure>
<figure><figcaption id="beforeTitle"></figcaption><div class="photo">
<img id="beforeMask" alt="Разметка предыдущего снимка"></div><div class="legend" id="beforeLegend"></div></figure>
<figure><figcaption><span id="to"></span><select id="new" aria-label="Текущий кадр"></select></figcaption>
<div class="photo"><img alt="Текущий год" id="after"><img alt="" class="layer"></div></figure>
<figure><figcaption id="afterTitle"></figcaption><div class="photo">
<img id="afterMask" alt="Разметка текущего снимка"></div><div class="legend" id="afterLegend"></div></figure>
<figure><figcaption>Разность · все классы</figcaption><div class="photo">
<img id="mask" alt="Маска изменения"></div></figure>
</div>
<div class="row"><div class="legend"><strong>Разность, пикс.</strong>
<span style="--swatch:#ff583b" id="added"></span><span style="--swatch:#3291ff" id="removed"></span>
<span style="--swatch:#af55e3" id="replaced"></span>
<span style="--swatch:#14323b">Без изменения</span><span style="--swatch:#97a7b7">Неизвестно</span></div>
<label>Маска кадра на его фото <input id="opacity" type="range" min="0" max="100" value="0">
<output id="alpha">0%</output></label></div>
<p class="stat" id="ratio"></p><p id="changes"></p>
<p id="consensus" class="hint" hidden>Есть несколько кадров за год. Выбор кадра меняет его фото и маску.
Разность учитывает только пиксели, где разметка всех кадров одного года согласуется.</p>
<p id="decision"></p>
<div class="scroll" id="verdicts"><table><thead>
<tr><th>Сценарий</th><th>P(1)</th><th>Порог модели</th><th>Прогноз</th><th>Метка</th><th>Решение на VAL</th></tr>
</thead><tbody id="caseRows"></tbody></table></div>
<p class="hint" id="identity"></p></div></section>
<footer class="hint">Цвета под масками обозначают классы COCO. При пересечении классов цвета смешиваются.
На карте разности фиолетовый означает, что в одном пикселе одна метка исчезла и другая появилась.
Доля учитывает каждый изменившийся пиксель один раз с прежним допуском на границах.
Фильтр класса отбирает события, на карте остаются изменения всех классов.
Небольшой участок может содержать реальную трещину. Различия COCO также могут возникать при неточном совмещении
и разметке. Сравнение показывает чувствительность к определению события. TEST не использован.</footer>
</main><section id="paper"></section><script>
"use strict";
const data=__DATA__, $=id=>document.getElementById(id);
const fmt=(x,n=4)=>x==null?"—":x.toFixed(n).replace(".",",");
const pct=x=>x==null?"—":fmt(x*100,2)+"%";
const cut=x=>String(x).replace(".",",")+"%";
const titles=[data.original?data.original+" пикс.":"Исходный",...data.areas.map(cut)];
const original=0;
const balances=split=>data.balance.filter(b=>b.split===split);
const train=balances("train"), val=balances("val");
const modes={fixed:"Исходные веса и порог",recalibrated:"Новый порог",retrained:"Переобучение"};
const full=data.scenarios.includes("retrained");
const results=(name,mode=$("scenario").value)=>data.metrics.filter(m=>
  m.model===name && (m.rule==="original" || m.scenario===mode));
const categories=r=>r.changed_categories?r.changed_categories.split("|"):[];
const low=data.areas.indexOf(3)+1, high=data.areas.indexOf(5)+1;
let rule=low, selection=[], position=0;
const selected=()=>rule?$("scenario").value:"fixed";
const available=()=>rule?data.scenarios:["fixed"];
const probability=(r,name,mode)=>mode==="retrained" && rule?r.fitted[rule-1][name]:r.scores[name];
const prediction=(r,name,mode)=>Number(probability(r,name,mode)>=results(name,mode)[rule].threshold);
function node(parent,tag,text,cls){
  const child=document.createElement(tag); child.textContent=text;
  if(cls)child.className=cls;
  parent.append(child); return child;
}
function choose(i){rule=i; update(true)}
function switchMode(mode){$("scenario").value=mode; update(true)}
titles.forEach((value,i)=>{node($("rules"),"button",value).onclick=()=>choose(i)});
for(const mode of data.scenarios)$("scenario").add(new Option(modes[mode],mode));
$("scenarioLabel").hidden=!full;
$("comparison").hidden=!full;
if(full){
  $("scenario").value="retrained";
  $("subset").add(new Option("VAL · решения расходятся","disagree"));
  $("budget").textContent="Для новых порогов лимит FPR на VAL равен "+pct(data.budget)+
    ". Те же события VAL участвовали в калибровке и выборе эпохи.";
}
for(const [file,title] of [["balance","Баланс"],["val","Метрики VAL"],["events","События"]]){
  const a=node($("links"),"a",title+" ↓"); a.href=data.prefix+"-"+file+".csv"; a.download="";
}
for(const name of data.models)$("model").add(new Option(name,name));
if(data.models.includes("pair_none"))$("model").value="pair_none";
for(const [key,items] of [["building",data.cases.map(x=>x.building_id)],["category",data.cases.flatMap(categories)]]){
  for(const name of [...new Set(items)].sort())$(key).add(new Option(name,name));
}
const ranges=["0%","0 < доля < "+cut(data.areas[0]),...data.areas.map((a,i)=>i===data.areas.length-1?
  "≥ "+cut(a):cut(a)+" – < "+cut(data.areas[i+1]))];
ranges.forEach((label,i)=>$("area").add(new Option(label,i)));
function chart(id,series,percent){
  const box=$(id); box.replaceChildren();
  const legend=node(box,"div","","legend");
  const x=i=>36+i*52, y=v=>145-127*v;
  let svg='<svg role="img" viewBox="0 0 376 177"><rect x="'+(x(rule)-20)+'" width="40" y="6" height="164" fill="#e1f3eb" rx="4"/>';
  for(const v of [0,.25,.5,.75,1]){
    svg+='<path stroke="#d7e4e6" d="M32 '+y(v)+'H366"/><text x="28" y="'+(y(v)+4)+'" text-anchor="end">'+
      (percent?cut(100*v):String(v).replace(".",","))+'</text>';
  }
  titles.forEach((s,i)=>{svg+='<text x="'+x(i)+'" y="163" text-anchor="middle">'+(i?s:"Исх.")+'</text>'});
  for(const [name,color,values] of series){
    node(legend,"span",name).style.setProperty("--swatch",color);
    let path="",pen=false;
    values.forEach((v,i)=>{
      if(v==null){pen=false;return}
      path+=(pen?" L":" M")+x(i)+" "+y(v); pen=true;
    });
    svg+='<path stroke="'+color+'" fill="none" stroke-width="2.1" d="'+path+'"/>';
    values.forEach((v,i)=>{
      if(v!=null)svg+='<circle fill="'+color+'" stroke="white" cx="'+x(i)+'" cy="'+y(v)+'" r="'+(rule===i?5:3.4)+
        '"><title>'+name+" · "+titles[i]+" · "+(percent?pct(v):fmt(v))+'</title></circle>';
    });
  }
  box.insertAdjacentHTML("beforeend",svg+"</svg>");
}

function row(target,title,values,active,callback){
  const tr=node($(target),"tr","",active?"active":"");
  node(node(tr,"td",""),"button",title).onclick=callback;
  for(const value of values)node(tr,"td",value);
}
const columns=m=>[fmt(m.building_weighted_ap),fmt(m.negative_ap),fmt(m.roc_auc),fmt(m.f1),
                  pct(m.recall),pct(m.actual_fpr),m.fp,m.fn];
const counts=b=>b.positive+" / "+b.negative;
function compareModes(){
  const name=$("model").value, key=$("measure").value;
  const labels=["Исх.","Калибровка","Переобучение"], colors=["#bc4e18","#4757b0","#067369"];
  chart("variants",data.scenarios.map((mode,i)=>[labels[i],colors[i],results(name,mode).map(m=>m[key])]),
        ["recall","actual_fpr","f1"].includes(key));
  $("comparisonTitle").textContent=name+" · "+titles[rule];
  $("comparisonRows").replaceChildren();
  for(const mode of available()){
    const m=results(name,mode)[rule];
    row("comparisonRows",modes[mode],[fmt(m.threshold,5),...columns(m)],mode===selected(),()=>switchMode(mode));
  }
}
function update(keepEvent=false){
  const name=$("model").value, scores=results(name), metric=scores[rule], b=val[rule];
  $("method").textContent=rule===original?"Исходные метки, веса и пороги сохранённого запуска.":({
    fixed:"Веса и пороги решения зафиксированы при исходной разметке. Меняется только метка события.",
    recalibrated:"Исходные веса. Порог решения для каждой модели заново подобран на VAL по выбранной разметке.",
    retrained:"Веса обучены заново на TRAIN для выбранной доли площади. Эпоха и порог решения выбраны на VAL."
  })[selected()];
  if(full)compareModes();
  [...$("rules").children].forEach((el,i)=>el.setAttribute("aria-pressed",i===rule));
  $("stats").replaceChildren();
  for(const item of [train[rule],b]){
    const div=node($("stats"),"div","","card");
    node(div,"h3",item.split.toUpperCase()+" · метка 1");
    node(div,"div",fmt(item.positive_pct,2)+"% · "+item.positive+" из "+item.events,"stat");
    node(div,"small","Метка 0 · "+item.negative+" / сменили метку · "+item.relabelled+" / пропуск · "+item.skipped);
  }
  const div=node($("stats"),"div","","card");
  node(div,"h3","VAL · пропуски "+name);
  node(div,"div",metric.fn+" из "+b.positive+" событий","stat");
  node(div,"small","У "+metric.original_fn_below+" из "+scores[original].fn+" исходных пропусков новая метка 0");
  const teal="#067369", orange="#c24923", blue="#4757b0";
  chart("balance",[["TRAIN",teal,train.map(x=>x.positive_pct/100)],["VAL",orange,val.map(x=>x.positive_pct/100)]],true);
  chart("ranking",[["AP для 1",teal,scores.map(x=>x.building_weighted_ap)],
        ["AP для 0",orange,scores.map(x=>x.negative_ap)],["ROC-AUC",blue,scores.map(x=>x.roc_auc)]],false);
  chart("errors",[["Recall",teal,scores.map(x=>x.recall)],["FPR",orange,scores.map(x=>x.actual_fpr)],
        ["F1",blue,scores.map(x=>x.f1)]],true);
  $("caption").textContent="Классификаторы на VAL · "+titles[rule]+" · "+modes[selected()];
  $("baseline").textContent="AP постоянного прогноза для 1 и 0 · "+fmt(b.constant_ap)+" / "+fmt(b.constant_negative_ap);
  $("metrics").replaceChildren(); $("allRules").replaceChildren();
  for(const key of data.models){
    const m=results(key)[rule];
    row("metrics",key,[fmt(m.threshold,5),...columns(m),m.original_fn_below],key===name,
        ()=>{$("model").value=key; update(true)});
  }
  scores.forEach((m,i)=>row("allRules",titles[i],[counts(train[i]),counts(val[i]),...columns(m)],i===rule,()=>choose(i)));
  filter(keepEvent);
}
function accepts(r,model){
  const level=r.levels[rule], old=r.levels[original], kind=$("subset").value;
  if($("split").value && r.split!==$("split").value)return false;
  if($("building").value && r.building_id!==$("building").value)return false;
  if($("category").value && !categories(r).includes($("category").value))return false;
  const band=r.changed_pixels===0?0:1+r.levels.slice(1).reduce((a,b)=>a+b,0);
  if($("area").value!=="" && band!==Number($("area").value))return false;
  if(!kind)return true;
  if(kind==="flip")return level!==old;
  if(kind==="above")return level===1;
  if(kind==="below")return level===0;
  if(r.split!=="val")return false;
  if(kind==="disagree")return new Set(available().map(mode=>prediction(r,model,mode))).size>1;
  if(kind==="lost")return r.scores[model]<results(model)[original].threshold && old===1 && level===0;
  const predicted=prediction(r,model,selected());
  return kind==="fp"?predicted && level===0:!predicted && level===1;
}
function filter(keepEvent=false){
  const name=$("model").value, previous=selection[position];
  const distance=r=>rule?Math.abs(r.area_pct-data.areas[rule-1]):Math.abs(r.changed_pixels-(data.original||0));
  selection=data.cases.filter(r=>accepts(r,name)).sort((a,b)=>distance(a)-distance(b)||
    a.event_id.localeCompare(b.event_id));
  position=keepEvent?Math.max(0,selection.indexOf(previous)):0; show();
}
function picture(id,select,frames,year){
  const input=$(select), img=$(id);
  const previous=input.value;
  $(id+"Title").textContent="Маска COCO · "+year;
  input.replaceChildren(); input.hidden=frames.length===1;
  frames.forEach((_,i)=>input.add(new Option("Кадр "+(i+1)+" / "+frames.length,i)));
  if(previous && frames[Number(previous)]?.src===img.getAttribute("src"))input.value=previous;
  input.onchange=()=>{
    const frame=frames[Number(input.value)], legend=$(id+"Legend");
    img.parentElement.classList.remove("bad");
    img.onerror=()=>img.parentElement.classList.add("bad");
    img.src=frame.src;
    img.nextElementSibling.src=$(id+"Mask").src="data:image/png;base64,"+frame.mask;
    legend.replaceChildren();
    for(const [name,rgb] of frame.classes){
      node(legend,"span",name).style.setProperty("--swatch","rgb("+rgb.join(",")+")");
    }
    if(!frame.classes.length)legend.textContent="Нет размеченных классов";
  };
  input.onchange();
}
function show(){
  const r=selection[position], name=$("model").value;
  $("example").hidden=!r;
  $("counter").textContent=(r?position+1:0)+" / "+selection.length;
  $("back").disabled=position===0; $("next").disabled=position+1>=selection.length;
  $("description").textContent=r?r.building_id+" · "+r.previous_year+" → "+r.current_year:"Нет событий с этими фильтрами";
  $("meta").textContent=r?r.split.toUpperCase()+" · "+r.view_id+" · "+titles[rule]:"";
  if(!r)return;
  $("from").textContent="Фото · "+r.previous_year;
  $("to").textContent="Фото · "+r.current_year;
  picture("before","old",r.before,r.previous_year); picture("after","new",r.after,r.current_year);
  $("consensus").hidden=r.before.length===1 && r.after.length===1;
  $("mask").src="data:image/png;base64,"+r.mask;
  $("added").textContent="Появилось "+r.counts[0];
  $("removed").textContent="Исчезло "+r.counts[1];
  $("replaced").textContent="Смена класса "+r.counts[2];
  $("changes").textContent=classChanges(r);
  $("ratio").textContent=fmt(r.area_pct,4)+"% · "+r.changed_pixels+" из "+r.known_pixels+
    " известных пикселей · неизвестно "+r.unknown_pixels;
  let description="Метка COCO · исходная "+r.levels[original]+" → выбранная "+r.levels[rule];
  description+=" · при 3% "+r.levels[low]+" · при 5% "+r.levels[high];
  $("caseRows").replaceChildren();
  $("verdicts").hidden=r.split!=="val";
  if(r.split==="val"){
    const base=Number(r.scores[name]>=results(name)[original].threshold);
    description+=" · "+name+" · исходный прогноз "+base+" ("+(base===r.levels[original]?"верно":base?"FP":"FN")+")";
    for(const mode of available()){
      const m=results(name,mode)[rule], pred=prediction(r,name,mode), label=r.levels[rule];
      const tr=node($("caseRows"),"tr","",mode===selected()?"active":"");
      for(const value of [modes[mode],fmt(probability(r,name,mode),6),fmt(m.threshold,6),pred,label])node(tr,"td",value);
      node(tr,"td",pred===label?"Верно":pred?"Ложная тревога (FP)":"Пропуск (FN)",pred===label?"hit":"miss");
    }
  }else description+=" · для TRAIN показана только разметка";
  $("decision").textContent=description;
  $("identity").textContent="ID события · "+r.event_id;
}
function classChanges(r){
  return r.changes.length?"По классам, пикс. · "+
    r.changes.map(([name,plus,minus])=>name+" +"+plus+" / −"+minus).join("  ·  "):"Нет изменившихся классов";
}
$("model").onchange=()=>update(true);
$("scenario").onchange=()=>update(true);
$("measure").onchange=compareModes;
const filters=document.querySelectorAll("#filters select");
for(const s of filters)s.onchange=()=>{
  if(["fp","fn","lost","disagree"].includes($("subset").value)){
    if(s.id==="subset")$("split").value="val";
    else if($("split").value==="train")$("subset").value="";
  }
  filter();
};
$("reset").onclick=()=>{for(const s of filters)s.value=""; filter()};
$("review").textContent+=" · "+(val[low].positive-val[high].positive);
function reviewBand(){
  for(const s of filters)s.value="";
  $("split").value="val";
  $("area").value=String(low+1);
  rule=low;
  update();
  $("cases").scrollIntoView();
}
$("review").onclick=reviewBand;
$("printBand").disabled=val[low].positive===val[high].positive;
$("printBand").onclick=async()=>{
  const paper=$("paper"), button=$("printBand"), title=document.title;
  button.disabled=true;
  const band=data.cases.filter(r=>r.split==="val" && r.levels[low] && !r.levels[high])
    .sort((a,b)=>a.area_pct-b.area_pct || a.event_id.localeCompare(b.event_id));
  node(paper,"strong","VAL · 3% ≤ доля < 5% · "+band.length+" событий");
  node(paper,"p","Красный — появление, синий — исчезновение, фиолетовый — смена класса, серый — неизвестно. "+
    "Для нескольких кадров одного года разность учитывает согласованную разметку.");
  for(const [i,r] of band.entries()){
    const article=node(paper,"article","");
    node(article,"strong",(i+1)+" · "+r.view_id+" · "+r.previous_year+" → "+r.current_year+
      " · "+fmt(r.area_pct,4)+"% · "+r.changed_pixels+" / "+r.known_pixels+" пикс.");
    const strip=node(article,"div","","strip");
    for(const [frames,year] of [[r.before,r.previous_year],[r.after,r.current_year]]){
      const photo=node(strip,"div","Фото "+year), mask=node(strip,"div","Маска "+year);
      for(const frame of frames){
        node(photo,"img","").src=frame.src;
        node(mask,"img","","map").src="data:image/png;base64,"+frame.mask;
      }
    }
    node(node(strip,"div","Разность"),"img","","map").src="data:image/png;base64,"+r.mask;
    node(article,"div",classChanges(r));
    node(article,"div",r.event_id);
  }
  try{
    await Promise.all([...paper.querySelectorAll("img")].map(img=>img.decode()));
    document.body.classList.add("printing");
    document.title=data.prefix+"-val-3-5";
    window.print();
  }catch{
    alert("Не удалось подготовить снимки к печати. Проверьте доступ к исходным кропам.");
  }finally{
    document.title=title;
    document.body.classList.remove("printing"); paper.replaceChildren(); button.disabled=false;
  }
};
$("back").onclick=()=>{if(position>0){position--;show()}};
$("next").onclick=()=>{if(position+1<selection.length){position++;show()}};
$("opacity").oninput=()=>{
  $("alpha").textContent=$("opacity").value+"%";
  $("example").style.setProperty("--opacity",$("opacity").value/100);
};
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||["SELECT","INPUT"].includes(e.target.tagName))return;
  if(e.key==="ArrowLeft")$("back").click();
  if(e.key==="ArrowRight")$("next").click();
});
if(data.review)reviewBand();else update();
</script></body></html>"""
