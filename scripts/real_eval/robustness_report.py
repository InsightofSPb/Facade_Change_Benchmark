"""Evaluate saved robustness maps; thresholds are never fitted on perturbations."""
from __future__ import annotations

import csv
import html
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .robustness_common import (NATIVE, atomic_json, load_pair, load_prepared,
                                    read_json, safe_path, sha256)
    from . import real_gt_metrics as metrics
    from .real_gt_slices import evaluate_class_slices
except ImportError:
    from robustness_common import (NATIVE, atomic_json, load_pair, load_prepared,
                                   read_json, safe_path, sha256)
    import real_gt_metrics as metrics
    from real_gt_slices import evaluate_class_slices


METRICS = ('precision', 'recall', 'f1', 'iou', 'fpr', 'marked_fraction')
GROUP = ('cohort', 'comparison', 'hypothesis', 'condition', 'predictor', 'point')


def write_csv(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row)) or ['status']
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(rows)


class Thresholds:
    """Use synthetic frozen thresholds or already-computed standalone real LOFO."""
    def __init__(self, manifest, calibration_run=None):
        self.saved = manifest['source_summary']
        self.rows = None
        self.hashes = {}
        self.scope = 'synthetic_VAL_H0_frozen'
        if calibration_run is not None:
            root = Path(calibration_run).expanduser().resolve()
            provenance = read_json(root / 'provenance.json')
            metrics_root = Path(provenance['metrics_run']).expanduser().resolve()
            parent = read_json(metrics_root / 'provenance.json')
            if Path(parent['source_run']).resolve() != Path(manifest['source_run']).resolve():
                raise ValueError('LOFO calibration belongs to another source run')
            if parent.get('boundary_tolerance', 0) != manifest.get('boundary_tolerance', 0):
                raise ValueError('LOFO calibration uses different GT boundary tolerance')
            for name in ('thresholds.json', 'provenance.json'):
                self.hashes[str(root / name)] = sha256(root / name)
            self.hashes[str(metrics_root / 'provenance.json')] = sha256(metrics_root / 'provenance.json')
            expected = provenance.get('input_sha256', {}).get(str(metrics_root / 'provenance.json'))
            if expected and self.hashes[str(metrics_root / 'provenance.json')] != expected:
                raise ValueError('Original LOFO metadata changed')
            self.rows = read_json(root / 'thresholds.json')
            self.scope = 'real_VAL_standalone_LOFO_frozen'

    def get(self, method, variant, building, goal):
        if method in NATIVE:
            return None
        if self.rows is None:
            value = metrics.calibration(self.saved, (method, variant, 'previous', 'step_event'), goal)
            if value is None:
                raise ValueError(f'Missing frozen synthetic threshold: {method}/{variant}/{goal}')
            return float(value['threshold'])
        group = f'{method}:{variant}:previous:step_event'
        rows = [r for r in self.rows if r.get('family_kind') == 'standalone'
                and r.get('group') == group and r.get('heldout_building') == building
                and abs(float(r.get('goal', -1)) - goal) < 1e-12]
        if len(rows) != 1 or rows[0].get('status') != 'calibrated':
            raise ValueError(f'Missing frozen standalone LOFO threshold: {group}/{building}/{goal}')
        row = rows[0]
        if building in row.get('train_buildings', []) or not row.get('train_buildings'):
            raise ValueError('Invalid held-out facade in frozen LOFO threshold')
        value = row['threshold']
        if not np.isfinite(value) or row.get('operator', '>') != '>':
            raise ValueError('Invalid frozen threshold/operator')
        return float(value)


def aggregate(rows, extra=(), retain_empty=False):
    """Positive-frame P/R/F1/IoU; all-frame FPR; equal frames then facades."""
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, '') for k in (*GROUP, *extra))
        if retain_empty:
            groups.setdefault(key, [])
        if row['valid_pixels']:
            groups[key].append(row)
    output, facade_rows = [], []
    for key, members in sorted(groups.items(), key=lambda item: str(item[0])):
        header = dict(zip((*GROUP, *extra), key))
        by_facade = defaultdict(list)
        for row in members:
            by_facade[row['building_id']].append(row)
        facades = []
        for facade, values in sorted(by_facade.items()):
            current = dict(header, building_id=facade, pairs=len(values),
                           positive_pairs=sum(v['positive_pixels'] > 0 for v in values))
            for metric in METRICS:
                selected = [v[metric] for v in values if v.get(metric) is not None
                            and (metric in ('fpr', 'marked_fraction') or v['positive_pixels'] > 0)]
                current[metric] = float(np.mean(selected)) if selected else None
            facades.append(current)
            facade_rows.append(current)
        row = dict(header, facades=len(facades), pairs=len(members),
                   positive_pairs=sum(r['positive_pixels'] > 0 for r in members))
        for name in ('tp', 'fp', 'fn', 'tn', 'valid_pixels', 'positive_pixels', 'negative_pixels'):
            row[name] = sum(r[name] for r in members)
        for metric in METRICS:
            values = [r[metric] for r in facades if r[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
            row[metric + '_facades'] = len(values)
        output.append(row)
    return output, facade_rows


def _load_result(root, row, pair, condition, hypothesis):
    path = safe_path(root, row['artifact_path'])
    if sha256(path) != row['artifact_sha256']:
        raise ValueError(f'Result artifact changed: {row["unit_id"]}')
    with np.load(path, allow_pickle=False) as archive:
        support = archive['support'].copy()
        scores = archive['scores'].copy()
        reference = pair['source'] if hypothesis == 'H0' else pair['reference']
        source = pair['source'] if condition == 'original' else pair[condition]
        labels = np.where(pair['support'], 0, 255).astype(np.uint8) if hypothesis == 'H0' else pair['labels']
        if (support.dtype != bool or not np.array_equal(support, pair['support'])
                or not np.array_equal(archive['reference'], reference)
                or not np.array_equal(archive['source'], source)
                or not np.array_equal(archive['labels'], labels)):
            raise ValueError('Saved predictions do not match reviewed RGB/GT/support')
        if (scores.dtype != np.float32 or scores.shape != support.shape
                or not np.isfinite(scores[support]).all() or not np.isnan(scores[~support]).all()):
            raise ValueError('Invalid saved scores')
        native = archive['native_prediction'].copy() if row['method'] in NATIVE else None
        if native is not None and (native.dtype != bool or native.shape != support.shape):
            raise ValueError('Invalid native prediction')
    return dict(scores=scores, support=support, native=native, record=row)


def report(run_path, out_path, calibration_run=None, budgets=(.01, .05)):
    root, out = (Path(p).expanduser().resolve() for p in (run_path, out_path))
    run = read_json(root / 'run.json')
    prepared, manifest = load_prepared(run['prepared_path'])
    if sha256(prepared / 'manifest.json') != run['manifest_sha256']:
        raise ValueError('Prepared manifest changed since inference')
    if not budgets or any(not np.isfinite(b) or not 0 < b < 1 for b in budgets) or len(budgets) != len(set(budgets)):
        raise ValueError('Budgets must be distinct finite values between zero and one')
    for protected in (root, prepared, Path(manifest['source_run']), Path(manifest['snapshot'])):
        if out == protected or protected in out.parents or out in protected.parents:
            raise ValueError('Report output must be separate from input runs')
    if out.exists():
        raise FileExistsError('Use a new report output directory')
    threshold_source = Thresholds(manifest, calibration_run)
    methods = list(run['methods'])
    selection = read_json(run['selection_path'])
    if sha256(run['selection_path']) != run['selection_sha256']:
        raise ValueError('Reviewed selection changed since inference')
    chosen = set(selection['pair_ids'])
    pairs = [p for p in manifest['pairs'] if p['pair_id'] in chosen]
    units, unit_hashes = {}, {}
    for path in sorted((root / 'units').glob('*.json')):
        row = read_json(path)
        if row.get('pair_id') not in chosen or row.get('method') not in methods:
            raise ValueError('Unexpected result outside the reviewed run')
        key = (row['pair_id'], row['hypothesis'], row['condition'], row['method'])
        if key in units:
            raise ValueError('Duplicate result identity')
        units[key] = row
        unit_hashes[str(path)] = sha256(path)
    per_pair, class_rows, coverage, threshold_rows = [], [], [], []
    tasks = [('H1', 'original'), ('H1', 'exposure'), ('H1', 'shadow'), ('H0', 'exposure'), ('H0', 'shadow')]
    for pair_row in pairs:
        pair = load_pair(prepared, pair_row)
        identifier, building = pair_row['pair_id'], pair_row['building_id']
        loaded = {}
        for hypothesis, condition in tasks:
            for method in methods:
                row = units.get((identifier, hypothesis, condition, method))
                coverage.append(dict(pair_id=identifier, building_id=building, hypothesis=hypothesis,
                                     condition=condition, method=method,
                                     status=row.get('status', 'unknown') if row else 'unprocessed',
                                     error=row.get('error', '') if row else ''))
                if row and row['status'] == 'completed':
                    loaded[(hypothesis, condition, method)] = _load_result(root, row, pair, condition, hypothesis)

        def predict(item, method, goal):
            if method in NATIVE:
                return item['native']
            record = item['record']
            threshold = threshold_source.get(method, record['variant'], building, goal)
            threshold_rows.append(dict(method=method, variant=record['variant'], building_id=building,
                                       point=goal, threshold=threshold, scope=threshold_source.scope))
            return item['scores'] > threshold

        def emit(cohort, comparison, hypothesis, condition, predictor, components, goal):
            items = [loaded.get((hypothesis, condition, m)) for m in components]
            if any(item is None for item in items):
                return
            support = np.logical_and.reduce([item['support'] for item in items])
            if comparison:
                for m in components:
                    for cond in ('original', comparison):
                        other = loaded.get(('H1', cond, m))
                        if other is None:
                            return
                        support &= other['support']
            prediction = np.logical_and.reduce([predict(item, method, goal) for item, method in zip(items, components)])
            labels = np.where(support, 0, 255).astype(np.uint8) if hypothesis == 'H0' else pair['labels'].copy()
            labels[~support] = 255
            counts = metrics.evaluate_mask(prediction, labels)
            counts['marked_fraction'] = (counts['tp'] + counts['fp']) / counts['valid_pixels'] if counts['valid_pixels'] else None
            header = dict(cohort=cohort, comparison=comparison, hypothesis=hypothesis, condition=condition,
                          predictor=predictor, point='native' if goal is None else goal,
                          pair_id=identifier, building_id=building, sequence_id=pair_row['sequence_id'], frame=pair_row['frame'])
            per_pair.append({**header, **counts})
            if hypothesis == 'H1' and not comparison:
                for value in evaluate_class_slices(prediction, pair['reference_bits'], pair['source_bits'],
                                                  support, labels, manifest['categories']):
                    class_rows.append({**header, **value})

        recipes = [(m, [m]) for m in methods]
        for native in sorted(NATIVE & set(methods)):
            for gate in ('ssim', 'dinov2', 'semantic_dino', 'msdzip_abs', 'msdzip_mod256'):
                if gate in methods:
                    recipes.append((native + '&' + gate, [native, gate]))
        for hypothesis, condition in tasks:
            all_ready = all((hypothesis, condition, m) in loaded for m in methods)
            for name, components in recipes:
                goals = (None,) if len(components) == 1 and components[0] in NATIVE else budgets
                for goal in goals:
                    emit('available', '', hypothesis, condition, name, components, goal)
                    if all_ready:
                        emit('common_methods', '', hypothesis, condition, name, components, goal)
                    if len(components) == 2:
                        # Recompute the native baseline on exactly the fusion cohort.
                        if all((hypothesis, condition, m) in loaded for m in components):
                            emit('fusion/' + name, '', hypothesis, condition, components[0], [components[0]], goal)
                            emit('fusion/' + name, '', hypothesis, condition, name, components, goal)
        for name, components in recipes:
            goals = (None,) if len(components) == 1 and components[0] in NATIVE else budgets
            for condition in ('exposure', 'shadow'):
                for goal in goals:
                    for side in ('original', condition):
                        emit('matched_original', condition, 'H1', side, name, components, goal)
        print(f'Метрики: {identifier}', flush=True)
    aggregate_rows, facade_rows = aggregate(per_pair)
    class_aggregate, _ = aggregate(class_rows, ('class_id', 'class_name', 'direction'), retain_empty=True)
    deltas = []
    base_index = {tuple(row[k] for k in ('comparison', 'predictor', 'point')): row for row in aggregate_rows
                  if row['cohort'] == 'matched_original' and row['condition'] == 'original'}
    for row in aggregate_rows:
        if row['cohort'] != 'matched_original' or row['condition'] == 'original':
            continue
        before = base_index[tuple(row[k] for k in ('comparison', 'predictor', 'point'))]
        delta = {k: row[k] for k in ('condition', 'predictor', 'point', 'pairs', 'facades')}
        for metric in METRICS:
            delta['original_' + metric] = before[metric]
            delta['perturbed_' + metric] = row[metric]
            delta['delta_' + metric] = row[metric] - before[metric] if row[metric] is not None and before[metric] is not None else None
        deltas.append(delta)
    out.mkdir(parents=True)
    tables = dict(per_pair=per_pair, per_facade=facade_rows, aggregate=aggregate_rows,
                  class_per_pair=class_rows, class_aggregate=class_aggregate, coverage=coverage, deltas=deltas)
    for name, rows in tables.items():
        write_csv(out / (name + '.csv'), rows)
    unique_thresholds = list({(r['method'], r['variant'], r['building_id'], r['point']): r for r in threshold_rows}.values())
    atomic_json(out / 'thresholds.json', unique_thresholds)
    notes = [
        'Exploratory real VAL robustness on human-selected pairs; GT-enriched selection is not full-dataset performance.',
        'PREVIOUS only. H1 labels are source COCO class-bitset transitions on known annotation support at both dates.',
        'H0 is the same real source image versus its photometric perturbation; all geometric-support pixels are unchanged.',
        'H0 FPR and FPR on negative pixels of real changing pairs are separate rows.',
        'Thresholds are frozen from unperturbed calibration; they are not fitted on this reviewed or perturbed subset.',
        'P/R/F1/IoU average positive frames within each facade, then facades. FPR/marked fraction use all evaluable frames.',
        'Counts sum pixel observations; class tables measure class-conditioned change localisation, not predicted semantic class accuracy.',
        'Failures are missing results, never zero masks. Compare available, common_methods, fusion families and matched_original separately.',
        'No TEST, retraining or HISTORY-memory reconstruction. Percent differences in deltas.csv are fractions; multiply by 100 for percentage points.',
    ]
    summary = dict(status='completed', inference_status=run.get('status', 'unknown'),
                   source_run=str(root), calibration_scope=threshold_source.scope,
                   selected_pairs=len(pairs), methods=methods, notes=notes, aggregate=aggregate_rows,
                   deltas=deltas, coverage=coverage)
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'run.json', dict(schema_version=1, kind='real_robustness_report',
                status='completed', source_run=str(root), inference_status=summary['inference_status'],
                calibration_scope=threshold_source.scope, budgets=list(budgets), no_model_inference=True))
    atomic_json(out / 'provenance.json', dict(manifest_sha256=sha256(prepared / 'manifest.json'),
                selection_sha256=run['selection_sha256'], unit_record_sha256=unit_hashes,
                calibration_sha256=threshold_source.hashes, script_sha256=sha256(__file__)))
    _html(out, summary, class_aggregate)
    print(f'Готово: {out / "report.html"}', flush=True)
    return summary


def _html(out, summary, classes):
    def table(rows, fields):
        cells = ['<table><thead><tr>' + ''.join('<th>' + html.escape(k) + '</th>' for k in fields) + '</tr></thead><tbody>']
        for row in rows:
            values = []
            for field in fields:
                value = row.get(field)
                if field in METRICS or field.startswith(('original_', 'perturbed_', 'delta_')):
                    value = '—' if value is None else f'{100 * value:.2f}'
                values.append('<td>' + html.escape(str(value if value is not None else '—')) + '</td>')
            cells.append('<tr>' + ''.join(values) + '</tr>')
        return ''.join(cells) + '</tbody></table>'
    content = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Устойчивость реальных пар</title>',
               '<style>body{font:16px system-ui;margin:24px;color:#172334;background:#f5f7fa}table{border-collapse:collapse;background:white;margin:16px 0;font-size:13px}td,th{padding:7px;border:1px solid #dce2e8;text-align:right}th{position:sticky;top:0;background:#e9eef5}td:first-child{text-align:left}section{overflow:auto}details{margin:18px 0}li{margin:7px 0}</style>',
               '<h1>Устойчивость на реальных VAL-парах</h1><p>Метрики в %. Разности — процентные пункты. Порог не меняется после аугментации.</p>',
               '<p>Состояние расчёта: ' + html.escape(summary['inference_status']) + '. Покрытие и отказы приведены отдельно.</p>',
               '<p>H0: один снимок и его изменённое освещение. H1: реальная временная пара с прежней разметкой. Отказы не считаются отсутствием изменений.</p>',
               '<p>Выбор по видимой разметке — диагностическая выборка, не оценка всего датасета.</p>',
               '<ul>' + ''.join('<li>' + html.escape(note) + '</li>' for note in summary['notes']) + '</ul>']
    fields = ['hypothesis', 'condition', 'predictor', 'point', *METRICS, 'pairs', 'positive_pairs', 'facades', 'tp', 'fp', 'fn', 'tn']
    for cohort in ('common_methods', 'available'):
        content += ['<h2>' + html.escape(cohort) + '</h2><section>', table([r for r in summary['aggregate'] if r['cohort'] == cohort], fields), '</section>']
    content += ['<h2>Изменение качества на совпадающих парах</h2><section>',
                table(summary['deltas'], ['condition', 'predictor', 'point', 'pairs', 'facades', 'original_f1', 'perturbed_f1', 'delta_f1', 'original_fpr', 'perturbed_fpr', 'delta_fpr']), '</section>',
                '<details><summary>По классам: локализация изменений в размеченных классах</summary><section>',
                table([r for r in classes if r['cohort'] == 'available' and r['direction'] == 'change'],
                      ['class_name', *fields]), '</section></details>',
                '<details><summary>Покрытие и отказы</summary><section>',
                table(summary['coverage'], ['pair_id', 'method', 'hypothesis', 'condition', 'status', 'error']), '</section></details>',
                '<p>Полные таблицы: <a href="aggregate.csv">aggregate.csv</a> · <a href="deltas.csv">deltas.csv</a> · <a href="class_aggregate.csv">class_aggregate.csv</a> · <a href="coverage.csv">coverage.csv</a></p></html>']
    (out / 'report.html').write_text('\n'.join(content), encoding='utf-8')


def _coverage(arrays, eligible):
    support, method = arrays["support"], arrays["method_support"]
    return dict(geometric_pixels=int(support.sum()), method_pixels=int(method.sum()),
                lost_geometric_pixels=int((support & ~method).sum()),
                lost_valid_pixels=int((eligible & ~method).sum()),
                valid_pixels=int(eligible.sum()), available_fraction=float(eligible.mean()))


def pair_metrics(arrays, threshold):
    """Project diagnostics on a fixed grid, without assuming known visibility."""
    from .real_gt_calibration import average_precision

    labels, scores = arrays["labels"], arrays["scores"]
    eligible = arrays["evaluable"]
    if not np.array_equal(eligible, labels != 255) or np.any(eligible & ~arrays["support"]):
        raise ValueError("Evaluation mask differs from supported known labels")
    row = _coverage(arrays, eligible)
    if threshold is None:
        row["threshold_reason"] = "no_authorised_frozen_threshold"
    if row["lost_geometric_pixels"] or not row["valid_pixels"]:
        reason = ("incomplete_method_support" if row["lost_geometric_pixels"]
                  else "empty_evaluation_support")
        return dict(row, status="unavailable", reason=reason, average_precision=None), None
    ap = average_precision(scores[eligible], labels[eligible])
    row.update(status="completed", average_precision=ap)
    if ap is None:
        row["average_precision_reason"] = "no_changed_pixels"
    if threshold is None:
        return row, None
    if type(threshold) not in (int, float) or not np.isfinite(threshold):
        raise ValueError("Invalid frozen threshold")
    prediction = scores > np.float32(threshold)
    return dict(row, **metrics.evaluate_mask(prediction, labels)), prediction


def control_metrics(arrays, output_kind, threshold, operator):
    """Score one full reference grid. A method cannot select its own denominator."""
    support, visible = arrays["support"], arrays["true_visibility"]
    eligible = support & visible & arrays["known"]
    labels = arrays["labels"]
    if (not np.array_equal(eligible, labels != 255)
            or not np.array_equal(arrays["target"][eligible], labels[eligible])):
        raise ValueError("Control labels differ from the fixed G/V/K target")
    row = dict(_coverage(arrays, eligible), visible_pixels=int((support & visible).sum()),
               known_pixels=int(arrays["known"].sum()),
               small_pixels=int((eligible & arrays["small_change"]).sum()))
    if row["lost_geometric_pixels"]:
        return dict(row, status="unavailable", reason="incomplete_method_support",
                    **dict.fromkeys(("tp", "fp", "fn", "tn", *METRICS, "recall_small")))
    if output_kind == "native_mask":
        prediction = arrays["native_prediction"]
    elif output_kind == "score" and operator in (">", ">=") and np.isfinite(threshold):
        compare = np.greater if operator == ">" else np.greater_equal
        prediction = compare(arrays["scores"], np.float32(threshold))
    else:
        raise ValueError("Missing or invalid control operating point")
    counts = metrics.evaluate_mask(prediction, labels)
    small = np.where(arrays["small_change"], labels, 255).astype(np.uint8)
    counts["recall_small"] = metrics.evaluate_mask(prediction, small)["recall"]
    counts["marked_fraction"] = float(prediction[eligible].mean()) if eligible.any() else None
    if not counts["tp"] and not counts["fp"]:
        counts["precision"] = None
    reasons = {"fpr": "no_stable_pixels", "recall": "no_changed_pixels",
               "recall_small": "no_small_changed_pixels", "precision": "no_predictions",
               "f1": "no_change_or_prediction", "iou": "no_change_or_prediction",
               "marked_fraction": "empty_support"}
    for key, reason in reasons.items():
        if counts[key] is None:
            row[key + "_reason"] = reason
    row.update(counts)
    row.update(status="completed" if eligible.any() else "unavailable",
               reason=None if eligible.any() else "empty_evaluation_support")
    return row


def control_tables(out, rows):
    """Keep calibration, D and X1 diagnostics out of matrix aggregation."""
    matrix = [row for row in rows if row["cohort"] == "matrix"]
    write_csv(out / "per_pair.csv", matrix)
    grouped = [dict(row, building_id=row["group_id"], comparison="", predictor=row["method"],
                    point=row["threshold_source"]) for row in matrix if row["status"] == "completed"]
    aggregates, _ = aggregate(grouped)
    write_csv(out / "aggregate.csv", aggregates)
    return dict(per_pair=matrix, aggregate=aggregates,
                diagnostics=[row for row in rows if row["cohort"] != "matrix"])


def final_layer_parity(scores, reference, support, tolerance):
    """Compare on common finite pixels and require both maps to cover all of G."""
    actual = np.isfinite(scores)
    expected = np.isfinite(reference)
    if actual.shape == expected.shape == support.shape:
        shared = support & actual & expected
    else:
        # There is no common native grid. Still emit the failed parity diagnostic.
        shared = np.zeros_like(support)
    error = float(np.max(np.abs(scores[shared] - reference[shared]))) if shared.any() else None
    passed = (np.array_equal(actual, support) and np.array_equal(expected, support)
              and np.isnan(scores[~support]).all() and np.isnan(reference[~support]).all()
              and error is not None and error <= tolerance)
    return dict(passed=passed, max_abs_error=error, atol=tolerance,
                geometric_pixels=int(support.sum()), shared_pixels=int(shared.sum()),
                layer_pixels=int(actual.sum()), reference_pixels=int(expected.sum()))


def layer_metrics(arrays, threshold):
    """CD-002 diagnostics plus recall on the fixed synthetic small-change region."""
    row, prediction = pair_metrics(arrays, threshold)
    if "small_change" in arrays:
        small = np.where(arrays["small_change"], arrays["labels"], 255).astype(np.uint8)
        row["small_pixels"] = int((small == 1).sum())
        row["recall_small"] = (metrics.evaluate_mask(prediction, small)["recall"]
                               if prediction is not None else None)
        if row["recall_small"] is None:
            row["recall_small_reason"] = row.get("reason", "no_small_changed_pixels")
    return row, prediction


def batch_map_metrics(arrays):
    """Describe the saved continuous map on its original evaluation grid."""
    row, _ = pair_metrics(arrays, None)
    return _stable_distribution(row, arrays)


def _stable_distribution(row, arrays):
    stable = arrays["evaluable"] & (arrays["labels"] == 0)
    row.update(positive_pixels=int((arrays["labels"] == 1).sum()),
               stable_pixels=int(stable.sum()), stable_scores=None)
    if row["status"] == "completed" and stable.any():
        # Linear interpolation at (n - 1) * q, including NumPy versions before 1.22.
        median, p95, p99 = np.quantile(arrays["scores"][stable], [.5, .95, .99])
        row["stable_scores"] = dict(median=float(median), p95=float(p95), p99=float(p99))
    return row


def condition_metrics(arrays, threshold, *, unavailable=None):
    """Add condition diagnostics without letting a method choose the evaluation area."""
    from .robustness_prepare import array_sha256

    g, eligible = arrays["support"], arrays["evaluable"]
    if unavailable is None:
        row, prediction = layer_metrics(arrays, threshold)
        row["scores_sha256"] = array_sha256(arrays["scores"])
    else:
        prediction = None
        row = _coverage(dict(support=g, method_support=np.zeros_like(g)), eligible)
        row.update(status="unavailable", reason=unavailable, average_precision=None)
    _stable_distribution(row, arrays)
    row.update(known_pixels=int(arrays["known"].sum()),
               covered_valid_pixels=row["valid_pixels"] - row["lost_valid_pixels"],
               support_sha256=array_sha256(g), evaluable_sha256=array_sha256(eligible),
               labels_sha256=array_sha256(arrays["labels"]))
    if row["average_precision"] is None:
        row["average_precision_reason"] = row.get("reason", "no_changed_pixels")
    if row["stable_scores"] is None:
        row["stable_scores_reason"] = row.get("reason", "no_stable_pixels")
    if threshold is None:
        row.update(threshold_reason="no_authorised_frozen_threshold", visible_pixels=None,
                   visible_pixels_reason="unknown_natural_visibility",
                   synthetic_occluded_pixels=int(arrays["synthetic_occlusion"].sum()))
    else:
        small = arrays["small_change"] & (arrays["labels"] == 1)
        visible = g & arrays["true_visibility"]
        row.update(visible_pixels=int(visible.sum()), hidden_pixels=int((g & ~visible).sum()),
                   hidden_small_pixels=int((g & ~visible & arrays["small_change"]).sum()),
                   small_pixels=int(small.sum()),
                   detected_small_pixels=(int((prediction & small).sum())
                                          if prediction is not None else None))
        if prediction is None:
            row.update(fp=None, fpr=None, recall_small=None, recall_small_reason=row["reason"])
        if row["fpr"] is None:
            row["fpr_reason"] = row.get("reason", "no_stable_pixels")
        reasons = {"recall": "no_changed_pixels", "precision": "no_predictions",
                   "f1": "no_change_or_prediction", "iou": "no_change_or_prediction"}
        for field, reason in reasons.items():
            if field in row and row[field] is None:
                row[field + "_reason"] = reason
    return row, prediction


def condition_comparisons(rows, variants):
    """Match all nine methods within each transition before averaging by building."""
    cases = {}
    for row in rows:
        key = row["pair_id"], row["condition"]
        identity = tuple(row[k] for k in ("building_id", "input_sha256", "support_sha256",
                                          "evaluable_sha256", "labels_sha256"))
        case = cases.setdefault(key, dict(pair_id=key[0], building_id=row["building_id"],
                                          identity=identity, maps={}, status="completed"))
        if row["variant"] in case["maps"] or case["identity"] != identity:
            raise ValueError(f"Duplicate variant or mismatched comparison inputs for {key}")
        case["maps"][row["variant"]] = row
        if row["status"] != "completed":
            case["status"] = "unavailable"

    groups = defaultdict(list)
    for (_, condition), case in cases.items():
        if set(case["maps"]) != set(variants):
            raise ValueError("Incomplete condition table")
        groups[condition, case["maps"]["rgb_diff"].get("hypothesis")].append(case)
    matched = []
    for (condition, hypothesis), group in groups.items():
        result = batch_comparisons(group, variants)
        result["condition"] = condition
        if hypothesis is not None:
            result["hypothesis"] = hypothesis
            for field in ("fpr", "recall_small"):
                for variant in variants:
                    by_building = defaultdict(list)
                    for case in group:
                        value = case["maps"][variant][field]
                        if case["status"] == "completed" and value is not None:
                            by_building[case["building_id"]].append(value)
                    means = [np.mean(values) for values in by_building.values()]
                    result["maps"][variant]["building_mean_" + field] = (
                        float(np.mean(means)) if means else None)
                    result["maps"][variant][field + "_building_count"] = len(means)
        matched.append(result)
    complete = [c for c in cases.values() if c["status"] == "completed"]
    return dict(case_count=len(complete), building_count=len({c["building_id"] for c in complete}),
                by_condition=matched)


def batch_comparisons(pairs, names):
    """Compare the same complete cases, averaging pairs within each building first."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["building_id"]].append(pair)

    def mean(values):
        return float(np.mean(values)) if values else None

    buildings = []
    for building, cases in groups.items():
        matched = [p for p in cases if p["status"] == "completed"]
        positive = [p for p in matched if p["maps"]["rgb_diff"]["positive_pixels"]]
        stable = [p for p in matched if p["maps"]["rgb_diff"]["stable_pixels"]]
        maps = {}
        for name in names:
            maps[name] = dict(
                mean_ap=mean([p["maps"][name]["average_precision"] for p in positive]),
                mean_stable_median=mean([p["maps"][name]["stable_scores"]["median"]
                                         for p in stable]))
        buildings.append(dict(
            building_id=building, requested=len(cases), pair_count=len(matched),
            pair_ids=[p["pair_id"] for p in matched], ap_pair_count=len(positive),
            ap_pair_ids=[p["pair_id"] for p in positive], stable_pair_count=len(stable),
            maps=maps))
    contributing = [b for b in buildings if b["ap_pair_count"]]
    comparisons = {}
    for name in names:
        values = [b["maps"][name]["mean_ap"] for b in contributing]
        deltas = [v - b["maps"]["rgb_diff"]["mean_ap"] for v, b in zip(values, contributing)]
        comparisons[name] = dict(building_mean_ap=mean(values), delta_ap_vs_rgb_diff=mean(deltas))
    return dict(buildings=buildings, maps=comparisons,
                building_count=sum(b["pair_count"] > 0 for b in buildings),
                pair_count=sum(b["pair_count"] for b in buildings),
                stable_building_count=sum(b["stable_pair_count"] > 0 for b in buildings),
                stable_pair_count=sum(b["stable_pair_count"] for b in buildings),
                ap_building_count=len(contributing),
                ap_pair_count=sum(b["ap_pair_count"] for b in buildings))
