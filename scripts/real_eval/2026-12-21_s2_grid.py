"""Opt-in S2 measurements on verified S1 frame links and native predictions."""
from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from facade_change import preparation
from facade_change.history_features import Fingerprints
from . import semantic_report as report
from .robustness_common import digest, read_json, sha256
from .semantic_cache import Cache, hash_array


s1 = importlib.import_module('.2026-12-16_s1_check', __package__)
metrics = importlib.import_module('.2026-12-21_s2_metrics', __package__)
dino = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
SCHEMA = 's2-grid-v1'


def validate(config, categories):
    fields = {'schema', 'class_ids', 'linear_class_ids', 'connectivity', 'area_edges_px2',
              'seam_width_px', 'boundary_tolerance_px', 'path_tolerance_px'}
    if not isinstance(config, dict) or set(config) != fields or config['schema'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA} fields {sorted(fields)}')
    for key in ('class_ids', 'linear_class_ids', 'area_edges_px2'):
        values = config[key]
        if (not isinstance(values, list) or any(type(v) is not int for v in values)
                or len(values) != len(set(values))):
            raise ValueError(f'Expected unique integers in {key}')
    ids = set(config['class_ids'])
    if (not ids or not ids <= {c['id'] for c in categories}
            or not set(config['linear_class_ids']) <= ids):
        raise ValueError('S2 requires a subset of the selected ontology and declared linear IDs')
    edges = config['area_edges_px2']
    if not edges or edges[0] <= 1 or sorted(edges) != edges:
        raise ValueError('Expected strictly increasing area edges above one native pixel')
    if type(config['connectivity']) is not int or config['connectivity'] != 8:
        raise ValueError('S2 v1 requires 8-connected components')
    for key in ('seam_width_px', 'boundary_tolerance_px', 'path_tolerance_px'):
        if type(config[key]) is not int or config[key] < int(key == 'seam_width_px'):
            raise ValueError(f'Invalid native-pixel distance: {key}')


def layout(shape, origin, offset, rgb_hash):
    grid, _, masks = dino.crop_grid(shape, origin['crop_size'], origin['crop_stride'], offset)
    owners = dino.native_owners(grid, masks)
    grid.update(owners_sha256=hash_array(owners), rgb_sha256=rgb_hash)
    return grid, owners


def _check_worker(meta, expected, check):
    worker = meta['method_metadata']
    if (worker.get('native_grid') != expected
            or worker.get('worker_environment') != check['preflight']['environment']):
        raise ValueError('DINO worker grid, RGB, ownership or interpreter mismatch')


def _input(folder, key, names):
    with np.load(folder / 'cache/objects' / (key + '.npz'), allow_pickle=False) as source:
        return {name: source[name] for name in names if name in source}


def _not_applicable(reason):
    return dict(status='not_applicable', reason=reason)


class Diagnostics:
    """Keep S2 out of the control method list, frame counts and prediction identities."""

    def __init__(self, out, run, data, masks, checks, event):
        self.run = run
        self.checks = checks
        self.event = event
        self.shifts = {}
        self.errors = []
        self.cache = Cache(out / 'cache', event=event)
        protocol = run['s2_grid']
        self.config = protocol['config']
        validate(self.config, data.categories)
        self.fingerprints = fp = Fingerprints()
        for item in (protocol, run['input_config']):
            fp.add(item['path'], item['sha256'])
        for field, path in data.metadata['paths'].items():
            fp.add(path, data.metadata['sha256'][field])
        for item in run['images']:
            fp.add(item['image_path'], item['sha256'])
        for item in masks.values():
            fp.add(item['path'], item['sha256'])
        for name, checksum in run['source_sha256'].items():
            fp.add(Path(__file__).with_name(name), checksum)
        # SAM3 and YOLOE can appear in several plans. Hash each bound weight once.
        assets = {}
        for check in checks.values():
            if check['status'] != 'resources_checked':
                continue
            for owner in (check, check.get('detector', {})):
                bound = owner.get('preflight', {})
                for file in bound.get('files', {}).values():
                    if assets.setdefault(file['path'], file['sha256']) != file['sha256']:
                        raise ValueError(f"Conflicting preflight digests for {file['path']}")
                for source in bound.get('sources', {}).values():
                    for file in source.get('files', []):
                        fp.add(Path(source['root']) / file['path'], file['sha256'])
        for path, checksum in assets.items():
            fp.add(path, checksum)
        check = checks[s1.DINO]
        if check['status'] == 'resources_checked':
            audit = s1._dino_audit(check, data.metadata)
            if audit['known_checkpoint_train_holdout_overlap']:
                raise ValueError('S2 stopped on overlap with checkpoint TRAIN')
            if audit['training_manifest']:
                file = audit['training_manifest']
                fp.add(file['path'], file['sha256'])
        recipe = {k: v for k, v in data.config.items() if k != 'source_coco_sha256'}
        protocol.update(dataset_recipe_sha256=digest(recipe), source_sha256=fp.add(__file__),
                        metrics_sha256=fp.add(metrics.__file__),
                        preparation_sha256=fp.add(preparation.__file__))
        fp.verify()

    def _failure(self, key, name, error):
        reason = f'{type(error).__name__}: {error}'
        self.errors.append(dict(image_id=key, segmenter=name, reason=reason))
        self.event('s2_failed', **self.errors[-1])
        return dict(status='failed', reason=reason)

    def shift(self, folder, child, previous):
        """Schedule one true second grid pass only for a verified tiled DINO result."""
        binding = next((b for b in child['unit_bindings'].values()
                        if b['segmenter'] == s1.DINO), None)
        if not binding:
            return
        key = child['image']['image_id']
        try:
            for owner, issue in s1._artifact_errors(folder, child):
                if owner in (None, s1.DINO):
                    raise ValueError(issue)
            self.shifts[key] = self._shift(folder, child, binding, previous)
        except Exception as error:
            self.shifts[key] = self._failure(key, s1.DINO, error)

    def _shift(self, folder, child, binding, previous):
        check = self.checks[s1.DINO]
        origin = check['origin']
        phase = origin['crop_stride'] // 2
        shape, rgb_hash = child['grid']['shape'], child['rgb_sha256']
        zero = layout(shape, origin, 0, rgb_hash)[0]
        if not phase or len(zero['windows_xywh']) == 1:
            return _not_applicable('single window or zero half-stride')
        marker = folder / 'cache/records' / (binding['cache_key'] + '.json')
        control = read_json(marker)
        _check_worker(control['metadata'], zero, check)
        moved = layout(shape, origin, phase, rgb_hash)[0]
        if moved['windows_xywh'] == zero['windows_xywh']:
            return _not_applicable('unchanged native grid')
        preflight = check['preflight']
        options = dict(preflight['config'], s2_offset=phase)
        shifted = dict(check, preflight=dict(preflight, config=options))
        spec = dict(s1._native_spec(shifted, child), schema=SCHEMA, grid=moved,
                    preparation_sha256=self.run['s2_grid']['preparation_sha256'])
        key = self.cache.key(spec)
        old = (previous or {}).get('s2', {}).get('shift', {})
        reused = old.get('status') == 'completed'
        if reused:
            root = Path(self.run['resume_from'])
            if sha256(root / 'run.json') != self.run['parent_run_sha256']:
                raise ValueError('Parent run changed during S2 resume')
            inventory = read_json(root / 'run.json')['artifact_sha256']
            if old['cache_key'] != key or old['control_key'] != binding['cache_key']:
                raise ValueError('Stale shifted prediction key')
            s1.visual.copy_native(self.cache, root, inventory, key)
            saved = self.cache.get(spec)
            if (not saved or digest(saved[1]) != old['marker_sha256']
                    or saved[1]['artifact_sha256'] != old['artifact_sha256']):
                raise ValueError('Stale shifted native evidence')
            _, record = saved
            meta = record['metadata']
            _check_worker(meta, moved, shifted)
        else:
            rgb = _input(folder, child['input_cache_key'], ['rgb'])['rgb']
            if hash_array(rgb) != rgb_hash:
                raise ValueError('Source RGB changed before S2 shift')
            with s1.remote.SemanticPool(log_dir=self.cache.root.parent / 'logs') as pool:
                arrays, meta = s1._native_prediction(pool, shifted, rgb, dict(child))
            self.run['inference_performed'] = True
            _check_worker(meta, moved, shifted)
            record = self.cache.put(spec, arrays, meta)
        self.event('s2_reused' if reused else 's2_encoded', image_id=child['image']['image_id'],
                   cache_key=key)
        return dict(status='completed', cache_key=key, control_key=binding['cache_key'],
                    marker_sha256=digest(record), artifact_sha256=record['artifact_sha256'],
                    original=zero, shifted=moved, reused=reused,
                    elapsed_seconds=None if reused else meta['elapsed_seconds'],
                    request_seconds=None if reused else meta['request_elapsed_seconds'],
                    peak_memory_bytes=None if reused else meta['peak_memory_bytes'])

    def _read_shift(self, shift):
        key = shift['cache_key']
        marker = self.cache.root / 'records' / (key + '.json')
        path = self.cache.root / 'objects' / (key + '.npz')
        if (marker.is_symlink() or path.is_symlink()
                or digest(read_json(marker)) != shift['marker_sha256']
                or sha256(path) != shift['artifact_sha256']):
            raise ValueError('Shifted evidence changed before publication')
        arrays, _ = s1.visual.restored_arrays(self.cache, key)
        return arrays

    def _scores(self, frame, name, arrays, rows, grid):
        channels = {c['category_id']: c['channel'] for c in self.checks[name]['head']}
        for row in rows:
            cid = row['class_id']
            if cid not in self.config['class_ids']:
                continue
            result = dict(segmenter=name, class_id=cid, class_name=row['class_name'], grid=grid)
            if row['status'] == 'unsupported_class':
                yield dict(result, scores=dict(status=row['status']))
                continue
            i = channels[cid]
            target = (frame['packed'] & (1 << row['channel'])) != 0
            prediction = arrays['predictions'][i]
            covered = (arrays['class_covered'][i] if 'class_covered' in arrays
                       else arrays['covered'])
            scores = metrics.supervised(row, target, prediction, frame['valid'], covered,
                                        self.config)
            yield dict(result, scores=scores)

    def _comparison(self, frame, entry, first, shift):
        second = self._read_shift(shift)
        shape, rgb = frame['support'].shape, entry['rgb_sha256']
        check = self.checks[s1.DINO]
        origin = check['origin']
        left, right = [layout(shape, origin, offset, rgb)[1]
                       for offset in (0, origin['crop_stride'] // 2)]
        band = metrics.seam_band(left, right, self.config['seam_width_px'])
        shift['band_sha256'] = hash_array(band)
        shift['support_sha256'] = hash_array(frame['support'])
        rows = report.segmentation_metrics(
            None, second['predictions'], [c['name'] for c in check['head']],
            frame['packed'], frame['valid'], self.run['categories'],
            self.run['category_to_channel'])
        scores = list(self._scores(frame, s1.DINO, second, rows, 'shifted'))
        channels = {c['category_id']: c['channel'] for c in check['head']}
        for row in scores:
            if row['class_id'] in channels:
                i = channels[row['class_id']]
                row['change'] = metrics.disagreement(
                    first['predictions'][i], second['predictions'][i], frame['support'], band,
                    first['covered'] & second['covered'])
        return scores

    def _evaluate_frame(self, entry, source_rows, interrupted):
        key = entry['image_id']
        folder = Path(entry['run_path']).parent
        shift = self.shifts.get(key, dict(status='interrupted' if interrupted else 'unavailable',
                                          reason='No verified DINO control'))
        results, classes = {}, []
        if not source_rows:
            methods = {name: dict(status=m['status'], reason=m.get('reason'))
                       for name, m in entry['methods'].items()}
            return dict(methods=methods, classes=[], shift=dict(
                status='unavailable', reason='No verified native results'))
        frame = _input(folder, entry['input_cache_key'], ['packed', 'valid', 'support'])
        for name, method in entry['methods'].items():
            if method['status'] != 'completed' or 'cache_key' not in method:
                results[name] = dict(status=method['status'], reason=method.get('reason'))
                if name == s1.DINO:
                    shift = results[name]
                continue
            rows = [r for r in source_rows if r['segmenter'] == name]
            try:
                first = _input(folder, method['cache_key'],
                               ['predictions', 'covered', 'class_covered'])
                classes.extend(list(self._scores(frame, name, first, rows, 'control')))
                if name == s1.DINO:
                    if shift['status'] == 'completed':
                        classes.extend(self._comparison(frame, entry, first, shift))
                    results[name] = dict(status=shift['status'], reason=shift.get('reason'))
                else:
                    reason = ('fixed internal sliding grid' if name == s1.GLA else
                              'whole-image inference without movable tiles')
                    results[name] = _not_applicable(reason)
            except Exception as error:
                results[name] = self._failure(key, name, error)
                if name == s1.DINO:
                    shift = results[name]
        native = {name: [m.get('cache_key'), m.get('artifact_sha256')]
                  for name, m in entry['methods'].items() if 'cache_key' in m}
        evaluation = digest(dict(protocol=self.run['s2_grid'], input=entry['input_cache_key'],
                                 control=native, shifted=shift.get('artifact_sha256')))
        return dict(methods=results, classes=classes, shift=shift, evaluation_key=evaluation)

    def evaluate(self, frames, rows, interrupted):
        try:
            self.fingerprints.verify()
            for entry in frames:
                key = entry['image_id']
                source_rows = [r for r in rows if r['image_id'] == key]
                entry['s2'] = self._evaluate_frame(entry, source_rows, interrupted)
        except (OSError, ValueError, KeyError) as error:
            self._failure(None, 'inputs', error)
        return dict(protocol=self.run['s2_grid'], errors=self.errors, **metrics.aggregate(frames))
