"""Small sequential comparisons and shared native-data preparation."""
from __future__ import annotations

import csv
import html
import importlib
import shutil
import subprocess
from pathlib import Path

from .io import finish_record, new_directory, run_record, sha256, write_json
from .pipeline import (ALIGNMENT_METHODS, LIGHTGLUE, MatcherUnavailable,
                       PairIntegrityError, read_json_snapshot, require_digest,
                       run_pair, select_pair)
from .preparation import validate_partitions


def batch_pairs(manifest, pairs=None, limit=3, split="all", allow_inferred_metadata=False):
    if "preparation" not in manifest:
        raise ValueError("Run 'facade_change prepare' on the existing manifest before a batch")
    validate_partitions(manifest["images"])
    if limit < 0:
        raise ValueError("limit must be >=0 (0 means all pairs)")
    if pairs:
        candidates = []
        for value in pairs:
            parts = value.split(":")
            if len(parts) != 2:
                raise ValueError(f"Expected --pair REFERENCE_ID:SOURCE_ID, got {value}")
            candidates.append({"reference_id": parts[0], "source_id": parts[1]})
    else:
        candidates = manifest["pairs"]
    selected, seen = [], set()
    for pair in candidates:
        reference, source = select_pair(manifest, pair["reference_id"], pair["source_id"], allow_inferred_metadata)
        partition = reference.get("split")
        if partition not in {"dev", "train", "val", "test"} or source.get("split") != partition:
            raise ValueError(f"Pair {pair} is excluded or crosses prepared partitions")
        if reference["sha256"] == source["sha256"]:
            raise ValueError(f"Pair {pair} contains identical image bytes")
        if split != "all" and partition != split:
            continue
        key = (str(reference["image_id"]), str(source["image_id"]))
        if key in seen:
            raise ValueError(f"Duplicate selected pair: {key}")
        seen.add(key)
        selected.append({"pair_id": "-".join(key), "reference_id": reference["image_id"],
                         "source_id": source["image_id"], "view_id": reference["view_id"],
                         "reference_year": reference["year"], "source_year": source["year"],
                         "building_id": reference.get("building_id"), "split": partition})
    if limit:
        selected = selected[:limit]
    if not selected:
        raise ValueError("No eligible temporal pairs for this selection")
    return selected


def comparison_counts(pairs, methods, rows):
    """Keep the same eligible-pair denominator, including failures and interruptions."""
    lookup = {(row['pair_id'], row['method']): row['status'] for row in rows}
    counts = {}
    for method in methods:
        statuses = [lookup.get((pair['pair_id'], method)) for pair in pairs]
        counts[method] = {status: statuses.count(status)
                          for status in ('passed', 'rejected', 'failed', 'unavailable')}
        counts[method].update(attempted=sum(status is not None for status in statuses),
                              not_attempted=statuses.count(None),
                              passed_fraction_of_eligible=statuses.count('passed') / len(pairs) if pairs else 0.)
    result = {'method_counts': counts}
    if 'sift' in methods and 'loftr' in methods:
        comparison = dict.fromkeys(('passed_both', 'sift_only', 'loftr_only', 'passed_neither',
                                    'not_fully_attempted'), 0)
        for pair in pairs:
            sift, loftr = (lookup.get((pair['pair_id'], method)) for method in ('sift', 'loftr'))
            if sift is None or loftr is None:
                comparison['not_fully_attempted'] += 1
            else:
                key = ('passed_both' if sift == loftr == 'passed' else 'sift_only' if sift == 'passed'
                       else 'loftr_only' if loftr == 'passed' else 'passed_neither')
                comparison[key] += 1
        result['sift_loftr_comparison'] = comparison
    return result


def write_batch_summary(out, pairs, methods, rows, derivatives):
    summary = {'eligible_pairs': len(pairs), 'requested_methods': methods,
               'attempted_runs': len(rows), 'failed_runs': sum(r['status'] == 'failed' for r in rows),
               'unavailable_runs': sum(r['status'] == 'unavailable' for r in rows),
               'rejected_runs': sum(r['status'] == 'rejected' for r in rows),
               'passed_routing_gate': sum(r['status'] == 'passed' for r in rows),
               'derivative_failures': sum('error' in d for d in derivatives.values()),
               'pair_count_by_split': {name: sum(p['split'] == name for p in pairs)
                                       for name in sorted({p['split'] for p in pairs})},
               **comparison_counts(pairs, methods, rows),
               'interpretation': 'Gate success is not dense alignment or damage accuracy'}
    write_json(out / 'summary.json', summary)
    lines = [f"Pairs: {len(pairs)}; methods: {', '.join(methods)}; runs: {len(rows)}",
             f"Passed routing gate: {summary['passed_routing_gate']}; rejected: {summary['rejected_runs']}; "
             f"failed: {summary['failed_runs']}; derivative failures: {summary['derivative_failures']}"]
    for method, counts in summary['method_counts'].items():
        lines.append(f"{method}: passed {counts['passed']}/{len(pairs)}; rejected {counts['rejected']}; "
                     f"failed {counts['failed']}; unavailable {counts['unavailable']}; "
                     f"not attempted {counts['not_attempted']}")
    if 'sift_loftr_comparison' in summary:
        counts = summary['sift_loftr_comparison']
        lines.append(f"SIFT/LoFTR: both passed {counts['passed_both']}; SIFT only {counts['sift_only']}; "
                     f"LoFTR only {counts['loftr_only']}; neither {counts['passed_neither']}; "
                     f"not fully attempted {counts['not_fully_attempted']}")
    lines.append('Inspect comparison.html; gate success requires visual review.')
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def comparison_page(out, pairs, methods, rows, derivatives, *, tables=(), review_html=""):
    lookup = {(row["pair_id"], row["method"]): row for row in rows}
    counts = comparison_counts(pairs, methods, rows)["method_counts"]
    totals = []
    for method, result in counts.items():
        if method == "geoscd_geometry":
            computed = sum(r["status"] == "computed_needs_review" for r in rows if r["method"] == method)
            label = f"{computed}/{len(pairs)} computed on the reference grid, pending review"
        elif review_html:
            label = f"{result['passed'] + result['rejected']}/{len(pairs)} computed, {result['rejected']} warnings"
        else:
            label = f"{result['passed']}/{len(pairs)} passed, {result['rejected']} rejected"
        totals.append(f"{html.escape(method)}: {label}, {result['failed']} failed, "
                      f"{result['unavailable']} unavailable, {result['not_attempted']} not attempted")
    frame = ("Each row shows the full reference frame at the same scale. Dark margins show each method's "
             "missing coverage. Click an image to enlarge it. Open details shows the original diagnostics."
             if review_html else "Raw photographs, native reference scale.")
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Facade comparison</title>',
             '<style>body{font:16px system-ui;margin:24px}td,th{padding:10px;vertical-align:top}'
             'td{border:1px solid #ccc}img{display:block;width:320px;max-width:100%}'
             '.bad{color:#a20}small{display:block;max-width:320px}a{display:block;margin:6px 0}</style>',
             f'<h1>Facade alignment comparison</h1><p>{frame} '
             'Overlay above; absolute RGB residual below. Gate results are routing heuristics; '
             'physical visibility and dense registration need visual review.</p>',
             '<p>' + '; '.join(totals) + '</p>']
    for title, header, values, note in tables:
        parts.append(f'<h2>{html.escape(title)}</h2><table><tr>')
        parts.extend(f'<th>{html.escape(cell)}</th>' for cell in header)
        parts.append('</tr>')
        for line in values:
            parts.append('<tr>' + ''.join(f'<td>{html.escape(cell)}</td>' for cell in line) + '</tr>')
        parts.append(f'</table><p>{html.escape(note)}</p>')
    columns = ''.join(f'<th>{html.escape(method)}</th>' for method in methods)
    parts.append(f'<table id="alignments"><tr><th>Pair</th>{columns}</tr>')
    for pair in pairs:
        if pair["split"] == "diagnostic":
            label = f"{pair['pair_id']} · {pair['building_id']} · {pair['wall_candidate_id']}"
        else:
            label = (f"{pair['view_id']}: source {pair['source_year']} → "
                     f"reference {pair['reference_year']} ({pair['pair_id']})")
        pid = html.escape(pair["pair_id"], quote=True)
        parts.append(f'<tr data-pair="{pid}"><th>' + html.escape(label) + '<br>' + html.escape(pair['split']))
        derivative = derivatives.get(pair['pair_id'])
        if derivative:
            for kind in ('crops', 'controls'):
                if derivative.get(kind):
                    parts.append(f'<a href="{html.escape(derivative[kind], quote=True)}/gallery.html">{kind}</a>')
            if derivative.get('error'):
                parts.append('<small class="bad">' + html.escape(derivative['error']) + '</small>')
        parts.append('</th>')
        for method in methods:
            row = lookup.get((pair['pair_id'], method))
            if not row:
                parts.append('<td>Not run</td>')
                continue
            if row['status'] in ('failed', 'unavailable'):
                parts.append('<td class="bad">' + html.escape(row['status'] + ': ' + row['error']) + '</td>')
                continue
            path = html.escape(row['path'], quote=True)
            metrics = row['diagnostics']
            gate = "warning" if review_html and row["status"] == "rejected" else row["status"]
            detail = ('Dense projection, pending review' if method == 'geoscd_geometry' else
                      f'inliers: {metrics["inliers"]}; gate: {gate}')
            device = 'cpu' if metrics['selected_method'] == 'sift' else metrics.get('forward_device')
            if device:
                detail += f' · {html.escape(device)}'
            route = "Route" if review_html else "Selected"
            stats = (f'<small>{route}: {html.escape(metrics["selected_method"])}; {detail}</small>'
                     f'<small>Overlap: {metrics["overlap_fraction_of_reference_support"]:.1%}</small>')
            if review_html:
                prefix = html.escape(row["preview_prefix"], quote=True)
                width, height = row["preview_size"]
                previews = ''.join(
                    f'<a href="{prefix}-{kind}.jpg" target="_blank" rel="noopener">'
                    f'<img loading="lazy" width="{width}" height="{height}" '
                    f'alt="{kind.title()}" src="{prefix}-{kind}.jpg"></a>'
                    for kind in ("overlay", "residual"))
            else:
                previews = (f'<img loading="lazy" alt="Overlay" src="{path}/overlay_preview.jpg">'
                            f'<img loading="lazy" alt="Residual" src="{path}/residual_preview.jpg">')
            content = previews + stats if review_html else stats + previews
            parts.append(f'<td><a href="{path}/gallery.html">Open details</a>{content}</td>')
        parts.append('</tr>')
    parts.extend(['</table>', review_html, '</html>'])
    (out / 'comparison.html').write_text('\n'.join(parts), encoding='utf-8')


def _bind_child(out, row, issued, pair, inputs, images):
    """Check the exact child record, including the observations used for each role."""
    folder = out / row["path"]
    path = folder / "run.json"
    label = f"Pair {pair['pair_id']}: {path}"
    if not issued and not folder.exists() and row["status"] == "failed":
        # A method can fail before creating any output.
        return

    def read_issued(name):
        file = folder / name
        try:
            data, digest = read_json_snapshot(file)
        except (OSError, ValueError) as exc:
            raise PairIntegrityError(f"{label}: cannot read {file}: {exc}") from exc
        if digest != issued.get(name):
            raise PairIntegrityError(f"{label}: changed or missing {file}")
        return data

    child = read_issued("run.json")
    if child["artifact_sha256"] != {k: v for k, v in issued.items() if k != "run.json"}:
        raise PairIntegrityError(f"{label}: changed child record or artifact index")

    temporal = images is not None
    kind = "pair_alignment" if temporal else "diagnostic_registration"
    if child.get("kind") != kind:
        raise PairIntegrityError(f"{label}: inconsistent child kind")
    config = child["config"]
    expected = inputs if temporal else {
        "pair_id": pair["pair_id"], "pairs_sha256": inputs["pairs_sha256"]}
    for key, value in {**expected, "method": row["method"]}.items():
        if config.get(key) != value:
            raise PairIntegrityError(f"{label}: inconsistent {key}")
    for role in ("reference", "source"):
        image_id = str(pair[role + "_id"])
        selected = images[image_id] if temporal else pair[role]
        if config.get(role + "_id") != image_id:
            raise PairIntegrityError(f"{label}: inconsistent {role} ID")
        # A failure during input validation may precede observation selection.
        if "observations" not in child and row["status"] == "failed":
            continue
        if child.get("observations", {}).get(role) != selected:
            raise PairIntegrityError(f"{label}: inconsistent {role} observation")

    status = row["status"]
    if status in ("passed", "rejected"):
        status = "completed_needs_review" if status == "passed" else "completed_rejected"
        if not temporal:
            status = "diagnostic_" + status
        for name in ("geometry.json", "overlap.png", "diagnostics.json"):
            if name not in issued:
                raise PairIntegrityError(f"{label}: missing {name}")
        if read_issued("diagnostics.json") != row["diagnostics"]:
            raise PairIntegrityError(f"{label}: inconsistent diagnostics.json")
    else:
        row["attempts"] = child.get("attempts", [])
    if child["status"] != status:
        raise PairIntegrityError(f"{label}: inconsistent child status")


def _write_batch_json(out, name, value, expected_files):
    """Check the previous version before advancing a partial batch result."""
    path = out / name
    if name in expected_files:
        require_digest(path, expected_files[name], "Previous batch evidence")
    write_json(path, value)
    try:
        saved, digest = read_json_snapshot(path)
    except (OSError, ValueError) as exc:
        raise PairIntegrityError(f"Cannot read {path}: {exc}") from exc
    if saved != value:
        raise PairIntegrityError(f"Unexpected batch evidence in {path}")
    expected_files[name] = digest


def _publish_registration(out, record, exchange, rows, pairs, methods):
    """Do not overwrite a missing or substituted partial exchange."""
    path = out / "registration.json"
    if "registration_sha256" in record:
        require_digest(path, record["registration_sha256"], "Previous registration")
    config = record["config"]
    try:
        document = exchange.registration(rows, config, pairs, methods)
    except ValueError as exc:
        raise PairIntegrityError(f"{config['pairs_path']} -> {path}: {exc}") from exc
    write_json(path, document)
    saved, fingerprint = exchange.read_document(path)
    if saved != document:
        raise PairIntegrityError(f"Unexpected registration projection in {path}")
    record["registration_sha256"] = fingerprint
    return document


def _verify_selection(config):
    if "pairs_path" in config:
        require_digest(config["pairs_path"], config["pairs_sha256"], "GEO candidates")
    else:
        pair_ids = ", ".join(p["pair_id"] for p in config["pairs"])
        require_digest(config["manifest_path"], config["manifest_sha256"],
                       f"Temporal selection ({pair_ids})")


def _finish_batch(out, record, status, expected_files, report):
    # Let the existing run writer index the actual files, but never advertise
    # completion or publish review credit before checking that index.
    finish_record(out, record, "verifying")
    index = record["artifact_sha256"]
    child_dirs = {name.rsplit("/", 1)[0] for name in expected_files if name.endswith("/run.json")}
    for name in index.keys() - expected_files.keys():
        if name.rpartition("/")[0] in child_dirs:
            raise PairIntegrityError(f"Undeclared child evidence: {out / name}")
    for name, issued in expected_files.items():
        if index.get(name) != issued:
            raise PairIntegrityError(
                f"Missing or changed batch evidence: {out / name} "
                f"(expected {issued}, indexed {index.get(name)})")
        # An early child may have changed while later files were being indexed.
        require_digest(out / name, issued, "Final batch evidence")
    if index.get("registration.json") != record.get("registration_sha256"):
        raise PairIntegrityError(f"Inconsistent registration digest: {out / 'registration.json'}")
    _verify_selection(record["config"])
    write_json(out / "evaluation.json", report)
    index["evaluation.json"] = sha256(out / "evaluation.json")
    record["status"] = status
    write_json(out / "run.json", record)


def run_batch(manifest_path, out, methods=None, pairs=None, limit=3, split="all",
              checkpoint="auto", device="cpu", max_side=1024, ransac_threshold=3., confidence=.4,
              seed=42, max_canvas_pixels=50_000_000, max_canvas_side=16000,
              allow_inferred_metadata=False, trust_checkpoint=False, download_weights=False,
              min_inliers=30, min_inlier_ratio=.2, min_hull_fraction=.1, min_overlap_fraction=.2,
              crops=False, tile_size=256, stride=128, min_valid_fraction=.8,
              controls=0, crop_method=None, *, lightglue_config=None,
              geo_pairs=None, media_root=None, judgments=None, preload_matchers=False, pending_methods=None):
    methods = list(methods or ["sift", "loftr", "cascade"])
    if len(set(methods)) != len(methods) or not set(methods) <= set(ALIGNMENT_METHODS):
        raise ValueError(f"Expected unique methods from {ALIGNMENT_METHODS}")
    if controls < 0 or (controls and not crops):
        raise ValueError("controls must be >=0 and requires --crops")
    if crops and (tile_size < 1 or stride < 1 or not 0 < min_valid_fraction <= 1):
        raise ValueError("Crops require positive tile size/stride and valid fraction in (0,1]")
    crop_methods = [name for name in methods if name != LIGHTGLUE]
    if crop_method is not None and crop_method not in crop_methods:
        raise ValueError("crop_method must be a selected sift, loftr or cascade")
    if crops and not crop_methods:
        raise ValueError("LightGlue is comparison-only")
    images = None
    if geo_pairs is not None:
        if (manifest_path is not None or pairs or split != "all" or allow_inferred_metadata
                or crops or crop_method or controls or limit < 0):
            raise ValueError("Diagnostic pairs cannot use temporal selection or crop export")
        exchange = importlib.import_module(".2026-12-21_registration", __package__)
        selected, inputs = exchange.read_candidates(geo_pairs, media_root)
        if limit:
            selected = selected[:limit]
    else:
        if manifest_path is None or media_root is not None:
            raise ValueError("Expected --manifest or --geo-pairs with --media-root")
        if crop_methods:
            crop_method = crop_method or ("cascade" if "cascade" in methods else crop_methods[0])
        manifest_path = Path(manifest_path).expanduser().resolve()
        manifest, digest = read_json_snapshot(manifest_path)
        selected = batch_pairs(manifest, pairs, limit, split, allow_inferred_metadata)
        inputs = {"manifest_path": str(manifest_path), "manifest_sha256": digest}
        images = {str(image["image_id"]): image.copy() for image in manifest["images"]}
    options = {"checkpoint": str(checkpoint) if isinstance(checkpoint, Path) else checkpoint,
               "device": device, "max_side": max_side,
               "ransac_threshold": ransac_threshold, "confidence": confidence, "seed": seed,
               "max_canvas_pixels": max_canvas_pixels, "max_canvas_side": max_canvas_side,
               "allow_inferred_metadata": allow_inferred_metadata,
               "trust_checkpoint": trust_checkpoint, "download_weights": download_weights,
               "min_inliers": min_inliers, "min_inlier_ratio": min_inlier_ratio,
               "min_hull_fraction": min_hull_fraction, "min_overlap_fraction": min_overlap_fraction}
    if LIGHTGLUE in methods and lightglue_config:
        options["lightglue_config"] = str(Path(lightglue_config).expanduser().resolve())
    config = {**inputs,
              "methods": methods, "pairs": selected, "alignment": options, "crops": crops,
              "tile_size": tile_size, "stride": stride, "min_valid_fraction": min_valid_fraction,
              "controls_per_pair": controls, "crop_method": crop_method}
    if pending_methods is not None:
        if (geo_pairs or crops or set(pending_methods) != {p["pair_id"] for p in selected}
                or not all(names and set(names) <= set(methods) for names in pending_methods.values())):
            raise ValueError("Expected missing methods for each selected temporal pair")
        config["pending_methods"] = pending_methods
    if judgments is not None:
        config["judgments_path"] = str(judgments)
    if preload_matchers:
        config["preload_matchers"] = True
    evaluation = importlib.import_module(".2026-12-21_alignment_evaluation", __package__)
    out = new_directory(out)
    kind = "alignment_and_data_batch" if geo_pairs is None else "diagnostic_registration_batch"
    record = run_record(kind, config)
    write_json(out / "run.json", record)
    rows, derivatives, matchers = [], {}, {}
    expected_files = {}
    rgb_comparisons = []
    try:
        if device.startswith("cuda") and any(method != "sift" for method in methods):
            if shutil.which("nvidia-smi"):
                state = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
                record["gpu_state_before_models"] = state.stdout or state.stderr
            else:
                record["gpu_state_before_models"] = "nvidia-smi unavailable; matcher will check CUDA"
            write_json(out / "run.json", record)
        if preload_matchers:
            from .pipeline import _matcher

            for name in ("loftr", LIGHTGLUE):
                if name in methods or (name == "loftr" and "cascade" in methods):
                    print(f"Loading {name} on {device} ...", flush=True)
                    matchers[name] = _matcher(name, device, checkpoint, confidence, trust_checkpoint,
                                              download_weights, lightglue_config)
                    print(f"Ready: {name} on {matchers[name].device}", flush=True)
        _write_batch_json(out, "selected_pairs.json", selected, expected_files)
        for index, pair in enumerate(selected, 1):
            label = pair.get("view_id", "diagnostic")
            print(f"Pair {index}/{len(selected)}: {label} {pair['pair_id']}", flush=True)
            # Arbitrary external IDs never enter a filesystem path.
            suffix = pair["pair_id"] if geo_pairs is None else f"{index:06d}"
            selection = ({"_manifest_snapshot": (manifest, inputs["manifest_sha256"])}
                         if geo_pairs is None else {"_candidate": pair})
            pair_results = {}
            for method in methods:
                if pending_methods is not None and method not in pending_methods[pair["pair_id"]]:
                    continue
                relative = f"{method}/pair-{suffix}"
                row = {"pair_id": pair["pair_id"], "method": method, "path": relative}
                issued = {}
                try:
                    metrics = run_pair(manifest_path, pair["reference_id"], pair["source_id"], out / relative,
                                       method=method, matchers=matchers, _issued=issued,
                                       **options, **selection)
                    row.update(status="passed" if metrics["quality_gate"]["passed"] else "rejected", diagnostics=metrics)
                    pair_results[method] = row
                    forward = metrics.get("forward_device")
                    where = f", forward on {forward}" if forward else ""
                    print(f"  {method}: {row['status']}, {metrics['inliers']} inliers{where}", flush=True)
                except PairIntegrityError as exc:
                    raise PairIntegrityError(f"Pair {pair['pair_id']} ({method}): {exc}") from exc
                except Exception as exc:
                    status = "unavailable" if isinstance(exc, MatcherUnavailable) else "failed"
                    row.update(status=status, error=f"{type(exc).__name__}: {exc}")
                    print(f"  {method}: {row['error']}", flush=True)
                _bind_child(out, row, issued, pair, inputs, images)
                expected_files.update({f"{relative}/{k}": v for k, v in issued.items()})
                rows.append(row)
                _write_batch_json(out, "results.json", rows, expected_files)
                if geo_pairs is not None:
                    document = _publish_registration(
                        out, record, exchange, rows, selected, methods)
                write_batch_summary(out, selected, methods, rows, derivatives)
                comparison_page(out, selected, methods, rows, derivatives)
            if geo_pairs is None:
                require_digest(manifest_path, inputs["manifest_sha256"], f"Pair {pair['pair_id']}")
            comparison = evaluation.common_rgb(
                out, pair["pair_id"], index, pair_results,
                _issued=expected_files)
            rgb_comparisons.append(comparison)
            _write_batch_json(out, "rgb_diff.json", rgb_comparisons,
                              expected_files)
            if crops:
                result = pair_results.get(crop_method)
                derivative = {"alignment_method": crop_method}
                derivatives[pair['pair_id']] = derivative
                if not result or result['status'] != 'passed':
                    derivative['error'] = f"No accepted {crop_method} alignment; crops not generated"
                else:
                    try:
                        from .derived import build_crops, controlled_examples
                        crop_path = f"pair-{pair['pair_id']}/crops"
                        summary = build_crops(out / result['path'], out / crop_path, tile_size=tile_size,
                                              stride=stride, min_valid_fraction=min_valid_fraction,
                                              split=pair['split'], group_id=pair.get('building_id') or 'unreviewed:' + pair['view_id'])
                        derivative.update(crops=crop_path, crop_summary=summary)
                        if summary['crop_count'] == 0:
                            raise ValueError("No crop met the requested valid-support fraction; inspect alignment/support")
                        if controls:
                            control_path = f"pair-{pair['pair_id']}/controls"
                            control_summary = controlled_examples(out / crop_path, out / control_path,
                                                                  seed=seed, max_crops=controls)
                            derivative.update(controls=control_path, control_summary=control_summary)
                    except Exception as exc:
                        derivative['error'] = f"{type(exc).__name__}: {exc}"
                        print(f"  derivatives: {derivative['error']}", flush=True)
                write_json(out / "derivatives.json", derivatives)
                comparison_page(out, selected, methods, rows, derivatives)
        if geo_pairs is not None:
            if exchange.validate_registration(document, inputs["pairs_sha256"], selected, methods):
                raise PairIntegrityError(f"Incomplete registration: {out / 'registration.json'}")
            expected_files["registration.json"] = record["registration_sha256"]
        _verify_selection(config)
        for name, issued in expected_files.items():
            if name.endswith("/run.json") or name == "registration.json":
                require_digest(out / name, issued, "Before evaluation")
        # Only now, with every H and routing decision frozen, open the review file.
        digest = inputs.get("pairs_sha256") or inputs["manifest_sha256"]
        report = evaluation.evaluate(selected, methods, rows, digest, judgments)
        record["judgments_sha256"] = report["judgments_sha256"]
        summary = write_batch_summary(out, selected, methods, rows, derivatives)
        with (out / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
            fields = ['pair_id', 'method', 'path', 'status', 'selected_method',
                      'raw_matches', 'matches', 'inliers', 'source_inlier_hull_fraction',
                      'reference_inlier_hull_fraction', 'overlap_pixels',
                      'reference_pixels', 'error']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                values = row.get('diagnostics', {})
                if not values and row.get("attempts"):
                    last = row["attempts"][-1]
                    values = {**last.get("diagnostics", {}), **last}
                writer.writerow({key: row.get(key, values.get(key, '')) for key in fields})
        record['summary'] = summary
        issues = (summary['failed_runs'] + summary['unavailable_runs']
                  + summary['rejected_runs'] + summary['derivative_failures'])
        status = 'completed_with_issues' if issues else 'completed_needs_review'
        if geo_pairs is not None:
            status = 'diagnostic_' + status
        _finish_batch(out, record, status, expected_files, report)
        return summary
    except KeyboardInterrupt:
        write_batch_summary(out, selected, methods, rows, derivatives)
        comparison_page(out, selected, methods, rows, derivatives)
        status = 'interrupted' if geo_pairs is None else 'diagnostic_interrupted'
        finish_record(out, record, status, 'Interrupted by user; completed child runs preserved')
        raise
    except Exception as exc:
        finish_record(out, record, 'failed', f'{type(exc).__name__}: {exc}')
        raise
