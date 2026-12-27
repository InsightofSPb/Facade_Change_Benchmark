"""Pair-level alternatives and explicit human selection from an align-all comparison."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter

from .alignment_session import load_session
from .io import finish_record, write_json
from .pipeline import ALIGNMENT_METHODS, LIGHTGLUE, require_digest

DENSE = "geoscd_geometry"
LABELS = {"sift": "SIFT", "loftr": "LoFTR", "cascade": "Cascade",
          LIGHTGLUE: "SP+LightGlue", DENSE: "GeoSCD*"}
SCHEMA = "facade-alignment-review-v1"
STRUCTURE = {"directional_chamfer_px": "min", "edge_f1_3px": "max", "gradient_ncc": "max"}
TIEBREAK = {"ssim": "max", "rgb_diff": "min", "coverage": "max"}
SUGGESTION_PROTOCOL = dict(version=1, structure=STRUCTURE, minimum_metrics=2, decimals=4,
                           ranking="lowest sum of dense ranks on common pixels within each pair",
                           tiebreak=list(TIEBREAK.items()), acceptance="explicit manual choice only")


def candidates(pairs, rows, index, manifest_sha256):
    """Bind the same review to original and replay galleries before paths are relativized."""
    expected = {(p["pair_id"], method) for p in pairs for method in LABELS}
    if {(r["pair_id"], r["method"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Expected one result per selected pair and method")
    options = {p["pair_id"]: {} for p in pairs}
    identities = []
    for row in rows:
        pid, method, status = row["pair_id"], row["method"], row["status"]
        path = row.get("path") or ""
        eligible = status == ("computed_needs_review" if method == DENSE else "passed")
        digest = index.get(path + "/run.json") if eligible else None
        identities.append((pid, method, status, digest))
        if eligible:
            if not digest:
                raise ValueError(f"Missing pair record for {pid}/{method}")
            options[pid][method] = dict(path=path, sha256=digest, via=row["diagnostics"]["selected_method"])
    raw = json.dumps([manifest_sha256, sorted(identities)], separators=(",", ":")).encode()
    return dict(schema=SCHEMA, key=hashlib.sha256(raw).hexdigest(), options=options)


def overlap(options):
    """Directional differences. Dense projections are candidates, never automatic passes."""
    available = {m: {pid for pid, choices in options.items() if m in choices} for m in LABELS}
    passed = set.union(*(available[m] for m in ALIGNMENT_METHODS))
    alternatives = {}
    for method, ids in available.items():
        alternatives[method] = dict(missed=sorted(options.keys() - ids),
                                    covered_by={m: sorted(other - ids) for m, other in available.items()})
    return dict(automatic_pairs=len(passed), dense_only=sorted(available[DENSE] - passed),
                no_candidate=sorted(options.keys() - passed - available[DENSE]), alternatives=alternatives)


def overlap_tables(summary):
    result, total = summary["method_overlap"], summary["eligible_pairs"]
    alternatives = result["alternatives"]
    header = ["Missed by", "Misses", *LABELS.values()]
    lines = []
    for method, row in alternatives.items():
        lines.append([LABELS[method], str(len(row["missed"])),
                      *["-" if m == method else str(len(row["covered_by"][m])) for m in LABELS]])
    title = (f"Pairs covered by another method | {result['automatic_pairs']}/{total} passed any gate, "
             f"{len(result['dense_only'])} GeoSCD only, {len(result['no_candidate'])} without candidates")
    note = ("Each cell counts column results on row misses. *GeoSCD counts projections awaiting review. "
            "Cascade tries LoFTR only if SIFT fails or misses the gate.")
    yield title, header, lines, note
    misses = alternatives["loftr"]
    if misses["missed"]:
        lines = []
        for pid in misses["missed"]:
            others = [LABELS[m] for m in ALIGNMENT_METHODS if pid in misses["covered_by"][m]]
            dense = "Review" if pid in misses["covered_by"][DENSE] else "-"
            lines.append([pid, ", ".join(others) or "-", dense])
        yield "LoFTR misses", ["Pair", "Other gates passed", "GeoSCD"], lines, ""


def suggest(qualities):
    """Compare distinct outputs on one mask. A missing metric is omitted for everyone."""
    if not qualities:
        return dict(method=None, reason="no_candidate")
    if any(not q.get("common_pixels") for q in qualities.values()):
        return dict(method=None, reason="no_support")
    if len(qualities) == 1:
        return dict(method=None, reason="only_option", only_option=next(iter(qualities)))

    # Dense ranks avoid mixing units or giving repeated values extra weight.
    values = {}
    for metric, direction in {**STRUCTURE, **TIEBREAK}.items():
        if all(q.get(metric) is not None and math.isfinite(q[metric]) for q in qualities.values()):
            sign = 1 if direction == "min" else -1
            values[metric] = {m: sign * round(q[metric], SUGGESTION_PROTOCOL["decimals"])
                              for m, q in qualities.items()}
    metrics = [k for k in STRUCTURE if k in values]
    if len(metrics) < SUGGESTION_PROTOCOL["minimum_metrics"]:
        return dict(method=None, reason="insufficient_structure", metrics=metrics)
    sums = dict.fromkeys(qualities, 0)
    for metric in metrics:
        column = values[metric]
        ordered = sorted(set(column.values()))
        for method, value in column.items():
            sums[method] += 1 + ordered.index(value)
    lowest = min(sums.values())
    leaders = [m for m, total in sums.items() if total == lowest]
    reason = "structure"
    for metric in TIEBREAK:
        if len(leaders) > 1 and metric in values:
            best = min(values[metric][m] for m in leaders)
            leaders = [m for m in leaders if values[metric][m] == best]
            reason = metric
    if len(leaders) > 1:
        return dict(method=None, reason="tie", metrics=metrics, rank_sums=sums)
    return dict(method=leaders[0], reason=reason, metrics=metrics, rank_sums=sums)


def add_suggestions(catalog, rows, index):
    """Annotate the gallery and CSV without changing the review key, gate or selected route."""
    lookup = {(r["pair_id"], r["method"]): r for r in rows}
    suggestions = {}
    # Prefer a standalone method when Cascade returns the very same warp.
    order = sorted(LABELS, key=lambda method: method == "cascade")
    for pid, options in catalog["options"].items():
        distinct, duplicates, seen = {}, {}, {}
        for method in order:
            if method not in options:
                continue
            option = options[method]
            quality = lookup[pid, method]["quality"]
            option["quality"] = quality
            identity = tuple(index[option["path"] + "/" + name]
                             for name in ("geometry.json", "source_rgb.png", "overlap.png"))
            if identity in seen:
                duplicates[method] = seen[identity]
            else:
                seen[identity] = method
                distinct[method] = quality
        advice = suggest(distinct)
        if duplicates:
            advice["same_as"] = duplicates
        suggestions[pid] = advice
        for method in LABELS:
            lookup[pid, method].update(suggested_method=advice["method"], suggestion_reason=advice["reason"],
                                      same_as=duplicates.get(method),
                                      structure_rank_sum=advice.get("rank_sums", {}).get(method))
    catalog["suggestions"] = suggestions
    return suggestions


def suggestion_table(suggestions):
    winners = Counter(s["method"] for s in suggestions.values() if s["method"])
    ranked = sum(winners.values())
    single = sum(s["reason"] == "only_option" for s in suggestions.values())
    title = (f"Review suggestions | {ranked}/{len(suggestions)} ranked, "
             f"{single} with one option, {len(suggestions) - ranked - single} without a clear choice")
    return (title, ["Review", *LABELS.values()], [["Suggested", *(str(winners[m]) for m in LABELS)]],
            "Lower sum of DCh, F1@3 and GradNCC ranks wins. Ties use SSIM, RGB-DIFF, then coverage. "
            "Every choice needs manual confirmation.")


def validate_review(catalog, payload):
    if (not isinstance(payload, dict) or payload.get("schema") != SCHEMA
            or payload.get("key") != catalog["key"]):
        raise ValueError("Review belongs to another comparison or has an invalid schema")
    decisions = payload.get("decisions")
    if not isinstance(decisions, dict) or decisions.keys() != catalog["options"].keys():
        raise ValueError("Review must include every original pair once")
    for pid, choices in catalog["options"].items():
        decision = decisions[pid]
        if not isinstance(decision, dict) or set(decision) != {"selected", "excluded", "rejected", "note"}:
            raise ValueError(f"Invalid review fields for {pid}")
        selected, rejected = decision["selected"], decision["rejected"]
        if (not isinstance(decision["excluded"], bool) or not isinstance(decision["note"], str)
                or not isinstance(rejected, list) or not all(isinstance(m, str) and m in choices for m in rejected)
                or len(set(rejected)) != len(rejected)
                or (selected is not None and (not isinstance(selected, str) or selected not in choices
                                             or selected in rejected or decision["excluded"]))):
            raise ValueError(f"Invalid or unavailable selection for {pid}")
    return decisions


def save_session(root, out, record, manifest, data, pairs, rows, catalog, payload):
    """Export a native session. No automatic fallback for unreviewed or excluded pairs."""
    decisions = validate_review(catalog, payload)
    images = {r["image_id"]: r for r in data["images"]}
    results = {(r["pair_id"], r["method"]): r for r in rows}
    saved, selected = [], Counter()
    fields = ("pair_id", "method", "reference_sha256", "source_sha256", "alignment_run_sha256",
              "state", "decision", "notes")
    with (out / "review.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for pair in pairs:
            pid = pair["pair_id"]
            choice, methods = decisions[pid], {}
            ref, src = (images[pair[role + "_id"]]["sha256"] for role in ("reference", "source"))
            chosen = None
            for method in LABELS:
                row = results[pid, method]
                name = "geoscd" if method == DENSE else method
                option = catalog["options"][pid].get(method, {})
                path = str(root / row["path"]) if row.get("path") else ""
                verdict = "reject" if method in choice["rejected"] else ""
                if method == choice["selected"]:
                    chosen, verdict = name, "accept"
                    selected[method] += 1
                methods[name] = dict(path=path, state=row["status"], review=verdict)
                writer.writerow([pid, name, ref, src, option.get("sha256", ""), row["status"], verdict,
                                 choice["note"]])
            status = "excluded" if choice["excluded"] else "chosen" if chosen else "pending"
            saved.append(dict(pair, methods=methods, selected_method=chosen, review_status=status,
                              selection_status="reviewed" if chosen else "unresolved"))
    counts = Counter(p["review_status"] for p in saved)
    summary = dict(eligible_pairs=len(pairs), chosen=counts["chosen"], excluded=counts["excluded"],
                   pending=counts["pending"], selected_by_method=dict(selected), evaluation_ready=False)
    config = record["config"]
    write_json(out / "inputs.json", dict(manifest=str(manifest), manifest_sha256=config["manifest_sha256"],
                                         images=data["images"], preparation=data["preparation"]))
    write_json(out / "pairs.json", saved)
    write_json(out / "summary.json", summary)
    require_digest(root / "run.json", config["source_run_sha256"], "Saved comparison record")
    finish_record(out, record, "completed")
    session = load_session(out)
    print(f"Reviewed session: {out}\n{len(session.selected)}/{len(pairs)} chosen, "
          f"{counts['excluded']} excluded, {counts['pending']} pending. Only chosen pairs are used.")
    return 0


def controls(catalog, methods):
    """Self-contained file:// review, with portable decisions and no server or network."""
    data = json.dumps(dict(catalog, methods=methods, labels=LABELS), ensure_ascii=True)
    return REVIEW_HTML.replace("__CATALOG__", data.replace("<", "\\u003c"))


REVIEW_HTML = r"""
<style>
body{color:#172d40;font:15px/1.45 system-ui,sans-serif;margin:20px}
h1,h2{letter-spacing:-.02em}h2{font-size:19px;margin:26px 0 8px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th{text-align:left;background:#edf2f7}td,th{padding:7px 10px;border:1px solid #d5dee6}
td{font-variant-numeric:tabular-nums}a{color:#085aab}
#alignments{width:100%;min-width:1060px;table-layout:fixed}
#alignments td,#alignments th{overflow-wrap:anywhere}
#alignments tr:first-child th{position:sticky;top:var(--bar-height);background:#193448;color:white;z-index:1}
#alignments img{width:100%;margin:5px 0}
#alignments small{font-size:13px;min-height:20px}
#alignments .suggested{background:#edf5ff;box-shadow:inset 0 0 0 3px #2266af}
.suggested .choices button:first-child{background:#15569c;color:white;border-color:#15569c}
.advice{background:white;border-left:3px solid #2266af;margin:12px 0;padding:9px;color:#164e89}
.advice.caution{border-color:#b57112;color:#824610;background:#fff9ed}
.advice small{font-weight:500;margin-top:3px}
.scores{border-top:1px solid #c8d6e0;padding-top:5px;margin-top:6px;font-size:13px}
.scores summary{font-weight:600;cursor:pointer;color:#164e89}
.scores div{display:flex;justify-content:space-between}
#alignments tr.excluded td{background:#f4f4f4}
#alignments .chosen{background:#e2f6ec;box-shadow:inset 0 0 0 3px #087455}
#alignments .rejected{background:#fff0eb;box-shadow:inset 0 0 0 2px #ac462e}
#alignments .rejected img,#alignments .excluded img{opacity:.55}
#alignments .rejected:hover img,#alignments .excluded:hover img{opacity:1}
#review{position:sticky;top:0;z-index:2;background:white;padding:10px 0;margin-top:24px;
        border-top:2px solid #193448;box-shadow:0 2px 0 #ced7de}
#review>div,.choices{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
#review strong{font-size:17px;margin-right:8px}#count{margin-right:auto;font-variant-numeric:tabular-nums}
#draft{color:#4b6172;margin-top:4px;font-size:13px}
button,select,textarea{font:500 14px system-ui;color:#183346;border:1px solid #9cadbd;
                       background:white;border-radius:6px;padding:6px 9px;cursor:pointer}
button:hover,select:hover{background:#e5f0ff;border-color:#1a68b2}
button:disabled{opacity:.55;cursor:default}
button:focus-visible,select:focus-visible,textarea:focus-visible{outline:3px solid #3799ff}
button[aria-pressed=true],#export{color:white;background:#087455;border-color:#087455}
.negative{color:#952e1a}button.negative[aria-pressed=true]{background:#a03620;border-color:#a03620}
.choices{margin:8px 0;min-height:33px}.choices button{flex:1;padding:6px;white-space:nowrap}
.verdict{display:block;color:#115e50;margin:12px 0 6px}
textarea{width:100%;resize:vertical;cursor:text;box-sizing:border-box;margin:9px 0}
</style>
<noscript>Enable JavaScript for filters and manual review. The original comparisons remain visible.</noscript>
<section id="review" hidden>
<div><strong>Manual review</strong><span id="count" aria-live="polite"></span>
<select id="filter" aria-label="Filter pairs">
<option value="all">All pairs</option><option value="miss">LoFTR misses</option>
<option value="dense">GeoSCD only</option><option value="pending">Pending</option>
<option value="chosen">Chosen</option><option value="excluded">Excluded</option></select>
<button id="import">Import review</button><input id="file" type="file" accept=".json" hidden>
<button id="csv">Chosen CSV</button><button id="export">Export review</button></div>
<div id="draft" role="status"></div>
</section>
<script>
(() => {
"use strict";
const {schema, key, methods, options, labels, suggestions} = __CATALOG__;
const get = id => document.getElementById(id);
const table = get("alignments"), bar = get("review"), filter = get("filter");
const storage = schema + "-" + key;
const ids = Object.keys(options);
let decisions = Object.fromEntries(ids.map(id => [id, {selected:null, excluded:false, rejected:[], note:""}]));
const pack = () => JSON.stringify({schema, key, decisions}, null, 2);
const status = d => d.excluded ? "excluded" : d.selected ? "chosen" : "pending";
function unpack(raw) {
    const data = JSON.parse(raw);
    if (data.schema !== schema || data.key !== key) throw Error("This review belongs to a different run.");
    const entries = data.decisions;
    if (!entries || Object.keys(entries).length !== ids.length) throw Error("Unexpected pair list.");
    for (const id of ids) {
        const d = entries[id], allowed = Object.keys(options[id]);
        if (!d || Object.keys(d).length !== 4 || typeof d.excluded !== "boolean" ||
            typeof d.note !== "string" || !Array.isArray(d.rejected) ||
            new Set(d.rejected).size !== d.rejected.length || d.rejected.some(m => !allowed.includes(m)) ||
            (d.selected !== null && (d.excluded || !allowed.includes(d.selected) || d.rejected.includes(d.selected))))
            throw Error("Invalid decision for pair " + id);
    }
    return entries;
}
function save() {
    try {
        localStorage.setItem(storage, pack());
        get("draft").textContent = "Draft saved in this browser. Export review to keep a portable copy.";
    } catch {
        get("draft").textContent = "Browser storage unavailable. Export review before closing.";
    }
}
function add(parent, tag, klass = "") {
    const e = document.createElement(tag);
    e.className = klass;
    parent.append(e);
    return e;
}
function action(parent, klass, fn) {
    const b = add(parent, "button", klass);
    b.onclick = () => { fn(); save(); render(); };
    return b;
}
function toggle(b, active, off, on) {
    b.textContent = active ? on : off;
    b.setAttribute("aria-pressed", String(active));
}
const methodName = m => labels[m].replace("*", "");
const reasons = {
    structure:"Lowest structural rank sum",
    ssim:"Tie broken by SSIM", rgb_diff:"Tie broken by RGB difference", coverage:"Tie broken by coverage",
    no_candidate:"No eligible result", no_support:"No shared pixels", tie:"Metrics tied",
    insufficient_structure:"Too few comparable structural metrics", only_option:"No independent alternative"
};
function showScores(cell, quality, advice, method) {
    const same = advice.same_as?.[method], sum = advice.rank_sums?.[method];
    const panel = add(cell, "details", "scores");
    add(panel, "summary").textContent = same ? "Same warp as " + methodName(same) :
        sum ? "Rank sum " + sum + " · scores" : "Scores";
    const metrics = {directional_chamfer_px:"DCh (px) ↓", edge_f1_3px:"F1@3 ↑",
                     gradient_ncc:"GradNCC ↑", ssim:"SSIM ↑", rgb_diff:"RGB-DIFF ↓"};
    for (const [k, label] of Object.entries(metrics)) {
        const line = add(panel, "div");
        add(line, "span").textContent = label;
        add(line, "span").textContent = quality[k] == null ? "—" : quality[k].toFixed(4);
    }
}
function setup(row) {
    const id = row.dataset.pair, available = options[id], head = row.cells[0];
    const advice = suggestions?.[id], pick = advice?.method;
    if (advice) {
        const box = add(head, "div", pick ? "advice" : "advice caution");
        box.textContent = pick ? "Suggested · " + methodName(pick) :
            advice.only_option ? "Only option · " + methodName(advice.only_option) : "Manual review";
        const q = Object.values(available)[0]?.quality;
        add(box, "small").textContent = reasons[advice.reason];
        if (q) add(box, "small").textContent = (100 * q.common_fraction).toFixed(1) + "% of reference scored";
    }
    const verdict = add(head, "span", "verdict"), note = add(head, "textarea");
    note.placeholder = "Review note";
    note.setAttribute("aria-label", "Note for " + id);
    note.oninput = () => { decisions[id].note = note.value; save(); };
    const exclude = action(head, "negative", () => {
        const d = decisions[id];
        d.selected = null;
        d.excluded = !d.excluded;
    });
    const buttons = [];
    methods.forEach((m, i) => {
        const cell = row.cells[i + 1], link = cell.querySelector("a");
        if (link) { link.target = "_blank"; link.rel = "noopener"; }
        if (!available[m]) {
            if (link) {
                const info = add(cell, "div", "choices negative");
                info.textContent = "Rejected by gate";
                cell.prepend(info);
            }
            return;
        }
        const group = add(cell, "div", "choices");
        cell.prepend(group);
        const use = action(group, "", () => {
            const d = decisions[id];
            d.selected = d.selected === m ? null : m;
            d.rejected = d.rejected.filter(item => item !== m);
        });
        const reject = action(group, "negative", () => {
            const d = decisions[id];
            if (d.selected === m) d.selected = null;
            if (d.rejected.includes(m)) d.rejected = d.rejected.filter(item => item !== m);
            else d.rejected.push(m);
        });
        if (advice) showScores(cell, available[m].quality, advice, m);
        buttons.push({m, cell, use, reject});
    });
    return () => {
        const d = decisions[id], state = status(d), mode = filter.value;
        row.hidden = !(mode === "all" || mode === state || (mode === "miss" && !available.loftr) ||
                       (mode === "unranked" && !pick) ||
                       (mode === "dense" && available.geoscd_geometry && Object.keys(available).length === 1));
        row.classList.toggle("excluded", d.excluded);
        verdict.textContent = d.selected ? "Chosen · " + methodName(d.selected) : d.excluded ? "Excluded" :
                              d.rejected.includes(pick) ? "Pending · suggestion rejected" : "Pending";
        if (note.value !== d.note) note.value = d.note;
        toggle(exclude, d.excluded, "Exclude pair", "Restore pair");
        for (const {m, cell, use, reject} of buttons) {
            const chosen = d.selected === m, bad = d.rejected.includes(m);
            const suggested = pick === m && !bad && state === "pending";
            cell.classList.toggle("suggested", suggested);
            cell.classList.toggle("chosen", chosen);
            cell.classList.toggle("rejected", bad);
            use.disabled = reject.disabled = d.excluded;
            toggle(use, chosen, suggested ? "Confirm" : "Use this", "Chosen ✓");
            toggle(reject, bad, "Reject", "Undo");
        }
        return !row.hidden;
    };
}
table.before(bar);
bar.hidden = false;
if (suggestions) filter.add(new Option("No ranking", "unranked"));
else bar.before(Object.assign(document.createElement("p"), {
    textContent:"No saved metrics. Run --from-run without --review-only to get suggestions."
}));
const jump = document.createElement("button");
jump.textContent = "Go to manual review";
jump.onclick = () => bar.scrollIntoView();
document.querySelector("h1").after(jump);
methods.forEach((m, i) => { table.rows[0].cells[i + 1].textContent = labels[m]; });
const updates = Array.from(table.querySelectorAll("tr[data-pair]"), setup);
function render() {
    const n = {chosen:0, excluded:0, pending:0};
    for (const id of ids) n[status(decisions[id])]++;
    const visible = updates.filter(update => update()).length;
    get("count").textContent = n.chosen + " chosen · " + n.excluded + " excluded · " + n.pending +
                               " pending  |  Showing " + visible + "/" + ids.length;
    get("csv").disabled = !n.chosen;
}
function download(name, body, type) {
    const a = document.createElement("a"), today = new Date();
    today.setMinutes(today.getMinutes() - today.getTimezoneOffset());
    a.download = today.toISOString().slice(0, 10) + "-alignment-" + name;
    a.href = URL.createObjectURL(new Blob([body], {type}));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
get("export").onclick = () => download("review-" + key.slice(0, 10) + ".json", pack(), "application/json");
get("csv").onclick = () => {
    const lines = ["pair_id,method,selected_method,path,alignment_run_sha256,suggested_method,suggestion_reason"];
    for (const id of ids) {
        const method = decisions[id].selected;
        if (!method) continue;
        const {via, path, sha256} = options[id][method];
        lines.push([id, method, via, path, sha256, suggestions?.[id].method, suggestions?.[id].reason].join(","));
    }
    download("chosen-" + key.slice(0, 10) + ".csv", lines.join("\r\n") + "\r\n", "text/csv");
};
get("import").onclick = () => get("file").click();
get("file").onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    try {
        const imported = unpack(await file.text());
        if (ids.some(id => { const d = decisions[id]; return d.selected || d.excluded || d.note || d.rejected.length; })
            && !confirm("Replace this browser draft with the imported review?")) return;
        decisions = imported;
        save();
        render();
    } catch (error) { get("draft").textContent = "Import failed. " + error.message; }
    finally { e.target.value = ""; }
};
filter.onchange = () => { render(); table.scrollIntoView(); };
new ResizeObserver(() => {
    table.style.setProperty("--bar-height", bar.offsetHeight + "px");
    table.style.scrollMarginTop = bar.offsetHeight + "px";
}).observe(bar);
try {
    const saved = localStorage.getItem(storage);
    if (saved) decisions = unpack(saved);
    get("draft").textContent = (saved ? "Draft restored. " : "") +
        (suggestions ? "Confirm the suggestion or use another result. " : "Use this chooses one result. ") +
        "Reject flags one result. Exclude pair removes it from the selection.";
} catch { get("draft").textContent = "Could not load a local draft. Import a review or export before closing."; }
render();
})();
</script>
"""
