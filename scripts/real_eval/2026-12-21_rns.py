"""S1.8 patch RNS. Only the isolated worker imports the external implementation."""
from __future__ import annotations

import importlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import semantic_remote as remote
from .robustness_common import sha256
from .semantic_cache import hash_array


visual = importlib.import_module('.2026-12-21_yoloe_visual', __package__)
REVISION = 'f5adb7ec2a02368a314f8c38a1664e932839fdd3'
SCORE = 'rns_inference_probability'
RECIPE = dict(revision=REVISION, model='ViT-B-16', pretrained='laion2b_s34b_b88k',
              proposals='None', use_text=True, budget=1, seed=100, k=4, steps=700,
              input='RGB, Resize keep_ratio (2048,448), ImageToTensorV2',
              support='approved single category, opaque, nearest, ignore 255',
              output='inference(rescale=True) and native argmax')
RUNTIME = {'kind', 'worker_python', 'worker_timeout', 'device', 'source_root',
           'clip_checkpoint', 'clip_sha256', 'bpe_sha256', 'versions'}


class Support(visual.SupportBank):
    """Validate the entire frozen pool, then group approved masks by first appearance."""

    def __init__(self, data, head, targets, manifest):
        super().__init__(data, head, targets, manifest, visual=False)
        self.head = head
        self.approved = {}
        for i, row in enumerate(self.plan['resolved']['classes']):
            for example in row['examples']:
                self.approved.setdefault(example['image_id'], {})[i] = example
        self.rows = [self._sample(key)[2] for key in self.approved]
        self.plan['candidates'] = self.rows

    def _sample(self, key):
        rgb, packed, opaque = self.data.load_image(key)
        rgb_hash = hash_array(rgb)
        labels = np.full(packed.shape, 255, np.uint8)
        masks, present = [], []
        for i, example in self.approved[key].items():
            category = self.head[i]['category_id']
            bit = 1 << self.data.category_to_channel[category]
            mask_hash = hash_array(opaque & ((packed & bit) != 0))
            if (example['rgb_sha256'], example['mask_sha256']) != (rgb_hash, mask_hash):
                raise ValueError('RNS TRAIN pixels changed after approval')
            masks.append(dict(category_id=category, mask_sha256=mask_hash))
            # Test the whole bitset, including classes outside the approved vocabulary.
            unique = opaque & (packed == bit)
            labels[unique] = i
            if unique.any():
                present.append(i)
        row = dict(image_id=key, masks=masks, channels=present, rgb_sha256=rgb_hash,
                   map_sha256=hash_array(labels))
        return rgb, labels, row

    def write(self, path, target):
        # Stream one candidate at a time. No source paths, IDs or target GT on the wire.
        def save(name, value):
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.save(stream, value, allow_pickle=False)

        with ZipFile(path, 'x') as archive:
            save('rgb', target)
            for i, row in enumerate(self.rows):
                rgb, labels, actual = self._sample(row['image_id'])
                if actual != row:
                    raise ValueError('RNS TRAIN support changed during comparison')
                save(f'train_{i}', rgb)
                save(f'map_{i}', labels)


def vocabulary(head, labels):
    expected = {str(row['category_id']) for row in head}
    if not isinstance(labels, dict) or set(labels) != expected:
        raise ValueError('Provide one RNS text label per domain COCO ID')
    values = list(labels.values())
    if (any(not isinstance(v, str) or not v.strip() or v != v.strip()
            or not v.isprintable() or ';' in v for v in values)
            or len({v.casefold() for v in values}) != len(head)):
        raise ValueError('RNS needs distinct single text labels without aliases')
    return [dict(name=c['name'], category_id=c['category_id'],
                 prompts=[labels[str(c['category_id'])]]) for c in head]


def check(config, head, support):
    code = {p.name: sha256(p) for p in (Path(__file__), Path(visual.__file__),
                                        Path(__file__).with_name('2026-12-21_rns_worker.py'))}
    result = dict(plan='S1.8', kind='rns', status='unavailable', head=head, code=code,
                  score_kind=SCORE, variant='domain', confidence=0., spatial_protocol=RECIPE,
                  decision_rule='exclusive upstream argmax')
    if support is None:
        return dict(result, reason='Missing frozen RNS TRAIN manifest')
    result['candidates'] = support.rows
    missing = [c['category_id'] for i, c in enumerate(head)
               if not any(i in r['channels'] for r in support.rows)]
    if missing:
        return dict(result, reason=f'No valid RNS TRAIN support for COCO IDs {missing}')
    spec = config['segmenters'].get('rns')
    if not isinstance(spec, dict) or spec.get('kind') != 'rns' or not spec.get('worker_python'):
        return dict(result, reason='Require segmenters.rns with kind=rns and worker_python')
    try:
        if set(spec) - RUNTIME - {'labels'}:
            raise ValueError('Unexpected RNS options')
        result['vocabulary'] = vocabulary(head, spec.get('labels'))
        options = {k: v for k, v in spec.items() if k in RUNTIME}
        options.setdefault('device', 'cuda:0')
        checked = remote.preflight_remote(options)
    except (OSError, ValueError, TypeError) as error:
        return dict(result, reason=str(error))
    except RuntimeError as error:
        return dict(result, status='failed', reason=str(error))
    result['preflight'] = checked
    if not checked['ok']:
        status = 'failed' if checked.get('integrity_error') else 'unavailable'
        return dict(result, status=status, reason=' | '.join(checked['errors']))
    try:
        for name, value in code.items():
            support.fingerprints.add(Path(__file__).with_name(name), value)
        for item in checked['files'].values():
            support.fingerprints.add(item['path'], item['sha256'])
        source = checked['sources']['rns']
        for item in source['files']:
            support.fingerprints.add(Path(source['root']) / item['path'], item['sha256'])
    except (ValueError, OSError) as error:
        return dict(result, status='failed', reason=str(error))
    return dict(result, status='resources_checked')


def bindings(check):
    return [{k: row[k] for k in ('rgb_sha256', 'map_sha256')} for row in check['candidates']]


def evidence(check, arrays, meta, rgb_sha256):
    """Map observed rows back to TRAIN IDs without compacting absent image/class slots."""
    if set(arrays) != {'scores', 'predictions', 'covered', 'extra__argmax',
                       'extra__neighbors', 'extra__fit_rows'}:
        raise ValueError('Unexpected RNS native arrays')
    details = meta['method_metadata']
    if (details['rgb_sha256'] != rgb_sha256 or details['support'] != bindings(check)
            or details['worker_environment'] != check['preflight']['environment']
            or details['steps'] != RECIPE['steps']):
        raise ValueError('Unbound RNS inputs or fit')
    ids = [c['category_id'] for c in check['head']]
    selected, valid = [], []
    slots = details['selected']
    indices = [s['index'] for s in slots]
    if not indices or indices != sorted(set(indices)):
        raise ValueError('Unexpected RNS support order')
    for slot in slots:
        i, channels = slot['index'], slot['channels']
        if type(i) is not int or not 0 <= i < len(check['candidates']):
            raise ValueError('Invalid RNS support index')
        row = check['candidates'][i]
        if (not channels or channels != sorted(set(channels))
                or not set(channels).issubset(row['channels'])):
            raise ValueError('Unexpected classes in RNS support')
        selected.append(dict(image_id=row['image_id'], class_ids=[ids[c] for c in channels]))
        valid.extend(c in channels for c in range(len(ids)))
    counts = [sum(k in s['class_ids'] for s in selected) for k in ids]
    if min(counts) < RECIPE['budget']:
        raise ValueError('RNS omitted a required class')
    neighbors = arrays['extra__neighbors']
    fitted = arrays['extra__fit_rows']
    grid = details['patch_hw']
    if (neighbors.dtype.kind not in 'iu' or neighbors.shape != (grid[0] * grid[1], RECIPE['k'])
            or not neighbors.size or np.any(neighbors < 0) or np.any(neighbors >= len(valid))
            or np.any(np.diff(np.sort(neighbors, axis=1), axis=1) == 0)
            or not np.asarray(valid)[neighbors].all() or fitted.dtype.kind not in 'iu'
            or not np.array_equal(fitted, np.unique(neighbors))):
        raise ValueError('Empty or invalid RNS retrieval or fitting rows')
    winner = arrays['extra__argmax']
    if (winner.dtype.kind not in 'iu' or not np.array_equal(winner, arrays['scores'].argmax(0))
            or not np.allclose(arrays['scores'].sum(0), 1., atol=1e-5)):
        raise ValueError('RNS scores or argmax differ from native output')
    covered, predictions = arrays['covered'], arrays['predictions']
    if covered.dtype != bool or covered.shape != winner.shape or not covered.all():
        raise ValueError('RNS requires complete native coverage')
    if (predictions.dtype != bool or predictions.shape != arrays['scores'].shape
            or any(not np.array_equal(mask, winner == i) for i, mask in enumerate(predictions))):
        raise ValueError('RNS predictions must be the one-hot native argmax')
    return dict(class_ids=ids, selected=selected, selected_counts=counts,
                patch_hw=grid, fit_rows=fitted.tolist(), fit_samples=details['fit_samples'],
                steps=details['steps'], seconds=details['seconds'])
