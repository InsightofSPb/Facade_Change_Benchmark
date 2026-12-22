"""S2 native-grid diagnostics. Label-free seams and supervised regions use different masks."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from . import real_gt_metrics as binary


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _expand(mask, radius):
    if not radius:
        return mask
    # Square neighbourhood, clipped to the native image.
    return cv2.dilate(mask.astype(np.uint8), None, iterations=radius).astype(bool)


def seam_band(first, second, width):
    """Width one includes both pixels incident to any internal owner transition."""
    edges = np.zeros(first.shape, bool)
    for owners in (first, second):
        horizontal = owners[:, 1:] != owners[:, :-1]
        vertical = owners[1:] != owners[:-1]
        edges[:, 1:] |= horizontal
        edges[:, :-1] |= horizontal
        edges[1:] |= vertical
        edges[:-1] |= vertical
    return _expand(edges, width - 1)


def disagreement(first, second, support, band, coverage):
    """Comparable pixels exclude prediction holes. Never consult the packed labels."""
    result = {}
    for name, region in (('near', band), ('far', ~band)):
        possible = support & region
        eligible = possible & coverage
        count = int(eligible.sum())
        changed = int(((first ^ second) & eligible).sum())
        result[name] = dict(changed=changed, comparable=count, rate=ratio(changed, count),
                            support=int(possible.sum()), lost=int((possible & ~coverage).sum()))
    near, far = result['near']['rate'], result['far']['rate']
    result['near_minus_far'] = None if None in (near, far) else near - far
    return result


def boundary(target, prediction, valid, tolerance):
    # An inner boundary requires a known, valid, opposite neighbour. Neither the
    # canvas edge nor a hole in the annotation is a negative observation.
    truth = target & valid & _expand(valid & ~target, 1)
    guess = prediction & valid & _expand(valid & ~prediction, 1)
    gt, pred = int(truth.sum()), int(guess.sum())
    matched_gt = int((truth & _expand(guess, tolerance)).sum())
    matched_pred = int((guess & _expand(truth, tolerance)).sum())
    score = None
    if gt or pred:
        score = (ratio(2 * matched_gt * matched_pred, matched_gt * pred + matched_pred * gt)
                 or 0.)
    return dict(target=gt, predicted=pred, matched_target=matched_gt,
                matched_prediction=matched_pred, f1=score)


def _connected(path, prediction, tolerance):
    """Only a simple annotated, one-pixel, two-ended 8-connected path is eligible."""
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    degree = cv2.filter2D(path.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    ends = path & (degree == 1)
    if ends.sum() != 2 or (degree[path] > 2).any():
        return None
    corridor = prediction & _expand(path, tolerance)
    _, components = cv2.connectedComponents(corridor.astype(np.uint8), connectivity=8)
    a, b = components[ends]
    return bool(a and a == b)


def _bins(edges):
    return [dict(min_px2=lo, max_exclusive_px2=hi, regions=0, hit=0, truncated=0,
                 positives=0, tp=0)
            for lo, hi in zip([1, *edges], [*edges, None])]


def regions(target, prediction, valid, linear, config):
    """Label the full stitched native mask once, never the per-window fragments."""
    edges = config['area_edges_px2']
    bins = _bins(edges)
    margin = config['path_tolerance_px']
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (target & valid).astype(np.uint8), connectivity=config['connectivity'])
    hits = np.bincount(labels[prediction & valid], minlength=n)
    cut = _expand(~valid, 1)
    cut[[0, -1], :] = True
    cut[:, [0, -1]] = True
    truncated = set(np.unique(labels[cut]))
    paths = connected = 0
    clipped = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        row = bins[np.searchsorted(edges, area, side='right')]
        row['regions'] += 1
        row['hit'] += int(hits[i] > 0)
        row['truncated'] += int(i in truncated)
        row['positives'] += area
        row['tp'] += int(hits[i])
        if i in truncated:
            clipped.append(dict(component=i, xywh=[x, y, w, h], area_px2=area))
        if linear and i not in truncated:
            roi = np.s_[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
            result = _connected(labels[roi] == i, (prediction[roi] & valid[roi]), margin)
            if result is not None:
                paths += 1
                connected += int(result)
    for row in bins:
        row.update(pixel_recall=ratio(row['tp'], row['positives']),
                   region_recall=ratio(row['hit'], row['regions']))
    reason = None if paths else ('no complete two-ended annotated path' if linear else
                                 'not a declared linear class')
    return bins, clipped, dict(paths=paths, connected=connected, fraction=ratio(connected, paths),
                               reason=reason)


def supervised(row, target, prediction, valid, covered, config):
    """Reuse the verified semantic counts. Coverage never gates the GT denominator."""
    keys = ('status', 'tp', 'fp', 'fn', 'tn', 'valid_pixels', 'positive_pixels',
            'recall', 'f1', 'iou', 'fpr', 'fn_outside_boxes', 'fn_inside_boxes')
    result = {k: row[k] for k in keys if k in row}
    if row['status'] == 'unsupported_class':
        return result
    if row['valid_pixels'] != int(valid.sum()):
        raise ValueError('Changed S2 supervision support')
    if not row['valid_pixels']:
        return dict(result, reason='no known valid opaque pixels')
    linear = row['class_id'] in config['linear_class_ids']
    bins, clipped, paths = regions(target, prediction, valid, linear, config)
    result.update(area_bins=bins, truncated_regions=clipped, endpoint_connectivity=paths,
                  native_boundary=boundary(target, prediction, valid,
                                           config['boundary_tolerance_px']),
                  lost_known=int((valid & ~covered).sum()),
                  empty_prediction=not bool((prediction & valid).any()),
                  absent_gt=not bool(row['positive_pixels']))
    return result

def _mean(values):
    selected = [value for value in values if value is not None]
    return dict(mean=ratio(sum(selected), len(selected)), contributors=len(selected))


def _pool(rows):
    """Pool counts within a building. Signed deltas use paired frames only."""
    scores = [r['scores'] for r in rows if r['scores']['status'] == 'evaluated']
    changes = [r['change'] for r in rows if 'change' in r]
    result = dict(frames=len(rows), supervised_frames=len(scores), seam_frames=len(changes))
    values = {}
    if scores:
        counts = {k: sum(s[k] for s in scores) for k in ('tp', 'fp', 'fn', 'tn')}
        result['counts'] = counts
        values.update(binary._metrics(counts))
        values['native_boundary_f1'] = _mean(
            s['native_boundary']['f1'] for s in scores)['mean']
        result['boundary_frames'] = sum(s['native_boundary']['f1'] is not None for s in scores)
        paths = [s['endpoint_connectivity'] for s in scores]
        result['paths'] = sum(p['paths'] for p in paths)
        values['connectivity'] = ratio(sum(p['connected'] for p in paths), result['paths'])
        result['area_bins'] = []
        for group in zip(*(s['area_bins'] for s in scores)):
            pooled = {k: sum(b[k] for b in group)
                      for k in ('regions', 'hit', 'truncated', 'positives', 'tp')}
            lo = group[0]['min_px2']
            result['area_bins'].append(dict(pooled, min_px2=lo,
                                             max_exclusive_px2=group[0]['max_exclusive_px2']))
            values[f'region_recall_from_{lo}'] = ratio(pooled['hit'], pooled['regions'])
            values[f'pixel_recall_from_{lo}'] = ratio(pooled['tp'], pooled['positives'])
    if changes:
        for band in ('near', 'far'):
            pooled = {k: sum(c[band][k] for c in changes)
                      for k in ('changed', 'comparable', 'lost', 'support')}
            result[band] = pooled
            values[band] = ratio(pooled['changed'], pooled['comparable'])
        paired = _mean(c['near_minus_far'] for c in changes)
        result['paired_frames'] = paired['contributors']
        values['near_minus_far'] = paired['mean']
    return dict(result, metrics=values)


def aggregate(frames):
    groups = defaultdict(list)
    for frame in frames:
        if frame['building_id'] is None:
            continue
        for row in frame.get('s2', {}).get('classes', []):
            if row['scores']['status'] == 'evaluated' or 'change' in row:
                key = row['segmenter'], row['class_id'], row['grid'], frame['building_id']
                groups[key].append(row)
    buildings, macro = [], []
    by_method = defaultdict(list)
    for (name, cid, grid, building), rows in groups.items():
        summary = _pool(rows)
        buildings.append(dict(segmenter=name, class_id=cid, grid=grid,
                              building_id=building, **summary))
        by_method[name, cid, grid].append(summary['metrics'])
    for (name, cid, grid), samples in by_method.items():
        fields = sorted(set().union(*samples))
        metrics = {key: _mean(s.get(key) for s in samples) for key in fields}
        macro.append(dict(segmenter=name, class_id=cid, grid=grid,
                          buildings=len(samples), metrics=metrics))
    return dict(per_building=buildings, macro_by_building=macro)
