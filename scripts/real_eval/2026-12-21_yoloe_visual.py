"""Frozen TRAIN support and batch-local YOLOE embeddings for S1.9."""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from facade_change.history_features import Fingerprints, progress
from facade_change.io import load_rgb, strict_json_decoder
from . import semantic_adapters as adapters
from .robustness_common import digest, read_json, sha256
from .semantic_cache import hash_array


yoloe = adapters.yoloe
MODES = {'yoloe_visual_1_sam3': 1, 'yoloe_visual_5_sam3': 5}
SCHEMA = 's1.9-visual-v1'


def _token(value):
    if type(value) not in (int, str) or str(value).strip().casefold() in (
            '', 'unknown', 'unresolved', 'pending', 'none', 'null', 'unverified'):
        raise ValueError('Unresolved support or target identity')
    return str(value).strip().casefold()


def _tokens(row, *fields):
    values = set()
    for key in fields:
        if key in row:
            raw = row[key]
            if isinstance(raw, dict):
                raw = list(raw.values())
            if isinstance(raw, list):
                if not raw:
                    raise ValueError(f'Empty lineage: {key}')
                values.update(map(_token, raw))
            else:
                values.add(_token(raw))
    return values


def _verified_rgb(row, fp):
    """Check the encoded file, then identify its native RGB independently of alpha."""
    path = Path(row['image_path'])
    label = f"{row['split'].upper()} {row['image_id']!r}"
    try:
        fp.add(path, row['sha256'])
        rgb, _ = load_rgb(path)
    except FileNotFoundError as error:
        raise ValueError(f'Missing image file for {label} at {path}') from error
    except (OSError, ValueError) as error:
        raise ValueError(f'Cannot verify {label} at {path} ({error})') from error
    if rgb.shape[:2] != (row['height'], row['width']):
        raise ValueError(f'Image dimensions differ for {label} at {path}')
    return hash_array(rgb)


def _parents(data, row):
    """Match every declared edge before opening any linked files."""
    ids = _tokens(row, 'source_image_id', 'parent_image_id', 'original_image_id',
                  'source_image_ids', 'source_frame_id', 'original_frame_id')
    hashes = _tokens(row, 'source_sha256', 'source_image_sha256', 'parent_sha256',
                     'original_sha256', 'parent_image_sha256')
    if not (ids or hashes):
        if row.get('is_derivative'):
            raise ValueError(f"Missing derivative lineage for image {row['image_id']!r}")
        return []
    missing_ids, missing_hashes = ids.copy(), hashes.copy()
    parents = []
    for key, item in data.images.items():
        if item['split'] not in ('train', 'val'):
            continue
        key_id = str(key).strip().casefold()
        checksum = item['sha256'].casefold()
        if key_id not in ids and (checksum not in hashes or key == row['image_id']):
            continue
        missing_ids.discard(key_id)
        missing_hashes.discard(checksum)
        parents.append(key)
    if missing_ids or missing_hashes:
        raise ValueError(f"Unresolved lineage for image {row['image_id']!r} in TRAIN/VAL "
                         f"(IDs {sorted(missing_ids)}, file SHA-256 {sorted(missing_hashes)})")
    return parents


def _identity(data, key, split, owners, fp, trail=()):
    _token(key)
    if key in trail:
        raise ValueError(f'Cyclic derivative lineage: {trail + (key,)}')
    row = data.images.get(key)
    if (not row or type(row['image_id']) is not type(key) or row['split'] != split
            or row.get('metadata_status') != 'reviewed' or row.get('identity_review_pending')
            or row.get('training_role') == 'auxiliary_semantic_train'
            or row.get('physical_disjointness_verified') is False):
        raise ValueError(f'Expected a reviewed {split} image: {key!r}')
    building = _token(row.get('building_id'))
    if owners.get(building) != split:
        raise ValueError(f'Unverified split membership: {key!r}')
    group = _token(row.get('physical_building_id',
                           row.get('building_group_id', row.get('group_id', building))))
    _token(row.get('view_id'))
    groups = _tokens(row, 'building_id', 'physical_building_id', 'group_id',
                     'source_building_id', 'parent_building_id', 'building_group_id')
    views = _tokens(row, 'view_id', 'source_view_id', 'parent_view_id')
    ids = _tokens(row, 'image_id', 'frame_id')
    hashes = _tokens(row, 'sha256')
    pixels, parent_groups = set(), set()
    for parent in _parents(data, row):
        item = data.images[parent]
        if item['split'] != split:
            other = item['split'].upper()
            raise ValueError(f'{split.upper()} {key} overlaps {other} {parent}')
        ancestor = _identity(data, parent, split, owners, fp, trail + (key,))
        groups.update(ancestor['groups'])
        views.update(ancestor['views'])
        ids.update(ancestor['ids'])
        hashes.update(ancestor['hashes'])
        pixels.update(ancestor['pixels'])
        parent_groups.add(ancestor['building_group'])
    missing = _tokens(row, 'source_rgb_sha256', 'parent_rgb_sha256') - pixels
    if missing:
        raise ValueError(f'Unresolved source RGB for image {key!r} ({sorted(missing)})')
    # Selected TRAIN examples get their own digest from _inputs. Targets and intermediate
    # files need only RGB, never the corresponding annotations or training transforms.
    if trail or split == 'val':
        pixels.add(_verified_rgb(row, fp))
    if len(parent_groups) > 1 or (parent_groups and group != building
                                 and group not in parent_groups):
        raise ValueError('Conflicting derivative building groups')
    if parent_groups:
        group, = parent_groups
    if any(owners.get(g, split) != split for g in groups):
        raise ValueError('Conflicting physical group membership')
    return dict(building_id=building, building_group=group, groups=sorted(groups),
                views=sorted(views), ids=sorted(ids), hashes=sorted(hashes),
                pixels=sorted(pixels))


def _overlap(left, right, fields):
    return any(set(left[k]).intersection(right[k]) for k in fields)


def _inputs(data, key, category, *, visual=True):
    rgb, packed, opaque = data.load_image(key)
    mask = opaque & ((packed & (1 << data.category_to_channel[category])) != 0)
    if not visual:
        return rgb, mask, dict(rgb_sha256=hash_array(rgb), mask_sha256=hash_array(mask))
    image, prompt = yoloe.visual_inputs(rgb, mask)
    return rgb, mask, dict(rgb_sha256=hash_array(rgb), mask_sha256=hash_array(mask),
                           image_tensor_sha256=hash_array(image),
                           prompt_tensor_sha256=hash_array(prompt),
                           transform=yoloe.transform(mask.shape))


def _owners(data):
    split = read_json(data.metadata['paths']['split'])
    return {_token(k): v for k, v in split['building_assignments'].items()}


def _resolve(data, head, candidates, owners, fp, *, visual=True, phase="проверка"):
    if set(candidates) != {c['category_id'] for c in head}:
        raise ValueError('Expected TRAIN candidates for every domain channel')
    classes = []
    method = "YOLOE Visual" if visual else "Retrieve-and-Segment"
    for c in progress(head, f"{method} · {phase} примеров TRAIN"):
        category = c['category_id']
        groups, first, repeats, seen = set(), [], [], []
        ids = candidates[category]
        if len(ids) > 5 or len(set(ids)) != len(ids):
            raise ValueError('Use at most five distinct examples per class')
        for key in ids:
            identity = _identity(data, key, 'train', owners, fp)
            group = identity['building_group']
            _, _, hashes = _inputs(data, key, category, visual=visual)
            identity['pixels'].append(hashes['rgb_sha256'])
            if any(_overlap(identity, old, ('ids', 'hashes', 'pixels')) for old in seen):
                raise ValueError(f'Repeated TRAIN example: {key!r}')
            seen.append(identity)
            example = dict(image_id=key, identity=identity, **hashes)
            (repeats if group in groups else first).append(example)
            groups.add(group)
        classes.append(dict(category_id=category, name=c['name'], examples=first + repeats))
    hashes = data.metadata['sha256']
    return dict(schema=SCHEMA, manifest_sha256=hashes['manifest'], split_sha256=hashes['split'],
                classes=classes)


def _manifest(resolved):
    fields = ('image_id', 'rgb_sha256', 'mask_sha256')
    classes = [dict(c, examples=[{k: e[k] for k in fields} for e in c['examples']])
               for c in resolved['classes']]
    return dict(resolved, classes=classes)


def freeze(data, head, candidates, *, visual=True):
    """Freeze curated TRAIN IDs. Only visual prompts require the YOLOE grid check."""
    return _manifest(_resolve(data, head, candidates, _owners(data), Fingerprints(),
                              visual=visual, phase="фиксация"))


def _condition(classes, name, count):
    rows = []
    for channel, entry in enumerate(classes):
        available = len(entry['examples'])
        used = count if available >= count else 0
        rows.append(dict(entry, channel=channel, requested=count, available=available, used=used,
                         status='available' if used else 'insufficient',
                         examples=entry['examples'][:used]))
    active = [r for r in rows if r['used']]
    return dict(mode=name, classes=rows, active_channels=[r['channel'] for r in active],
                active_class_ids=[r['category_id'] for r in active], revision=yoloe.REVISION,
                preprocessing=yoloe.PREPROCESS, aggregation=yoloe.REDUCER,
                callable=yoloe.VISUAL_CALLABLE, source_sha256=sha256(Path(__file__)))


class SupportBank:
    """Resolve all examples before preflight. Only new work can trigger encoding."""

    def __init__(self, data, head, targets, manifest, *, visual=True):
        self.data = data
        self.vectors = {}
        self.encodings = []
        self.fingerprints = fp = Fingerprints()
        path = Path(manifest['path'])
        fp.add(path, manifest['sha256'])
        frozen = strict_json_decoder().decode(path.read_text(encoding='utf-8'))
        for field in ('manifest', 'split', 'crops', 'source_coco', 'dataset'):
            fp.add(data.metadata['paths'][field], data.metadata['sha256'][field])
        owners = _owners(data)
        self.targets = {}
        for row in targets:
            key = row['image_id']
            self.targets[key] = _identity(data, key, 'val', owners, fp)
        candidates = {c['category_id']: [e['image_id'] for e in c['examples']]
                      for c in frozen['classes']}
        expected = _resolve(data, head, candidates, owners, fp, visual=visual)
        if digest(frozen) != digest(_manifest(expected)):
            raise ValueError('Frozen TRAIN examples, class order or dataset hashes differ')
        # Check even unused tails of a short list against every target.
        for entry in expected['classes']:
            for example in entry['examples']:
                key = example['image_id']
                row = data.images[key]
                fp.add(row['image_path'], row['sha256'])
                identity = example['identity']
                for target_id, target in self.targets.items():
                    for field in ('groups', 'views', 'ids', 'hashes', 'pixels'):
                        common = set(identity[field]).intersection(target[field])
                        if common:
                            label = 'decoded RGB SHA-256' if field == 'pixels' else field
                            raise ValueError(
                                f'TRAIN {key!r} overlaps VAL {target_id!r} on {label} '
                                f"{min(common)} (TRAIN IDs {identity['ids']}, "
                                f"VAL IDs {target['ids']})")
        fp.verify()
        self.conditions = {name: _condition(expected['classes'], name, count)
                           for name, count in MODES.items() if visual}
        recipe = {k: v for k, v in data.config.items() if k != 'source_coco_sha256'}
        self.plan = dict(manifest=manifest, resolved=expected, modes=self.conditions,
                         dataset_recipe_sha256=digest(recipe),
                         targets=[dict(image_id=k, **v) for k, v in self.targets.items()])

    def _encode_one(self, pool, options, vocabulary, example, category):
        rgb, mask, inputs = _inputs(self.data, example['image_id'], category)
        if any(example[k] != v for k, v in inputs.items()):
            raise ValueError('TRAIN input changed after preflight')
        arrays, meta = pool.encode_visual(options, vocabulary, rgb, mask)
        info = meta['method_metadata']
        if (adapters.asset_fingerprint(info['provenance']) != options['s1_assets_sha256']
                or info['revision'] != yoloe.REVISION or info['callable'] != yoloe.VISUAL_CALLABLE
                or info['preprocessing'] != yoloe.PREPROCESS
                or any(info[k] != v for k, v in inputs.items())):
            raise ValueError('YOLOE visual support provenance mismatch')
        return arrays['vector'], meta

    def encode(self, pool, options, vocabulary, condition):
        mode = condition['mode']
        start = len(self.encodings)
        vectors, means = [], []
        for row in condition['classes']:
            if not row['used']:
                continue
            members = []
            for example in row['examples']:
                key = row['category_id'], example['image_id']
                # Record each completed operation immediately. A later support or target
                # failure must not erase earlier work or charge another mode for it.
                if key in self.vectors:
                    vector, record = self.vectors[key]
                    hits = record['reused_by']
                    hits[mode] = hits.get(mode, 0) + 1
                else:
                    vector, meta = self._encode_one(pool, options, vocabulary, example, key[0])
                    record = dict(
                        mode=mode, category_id=key[0], image_id=key[1], reused_by={},
                        vector_sha256=hash_array(vector), elapsed_seconds=meta['elapsed_seconds'],
                        request_seconds=meta['request_elapsed_seconds'],
                        peak_memory_bytes=meta['method_metadata'].get('peak_memory_bytes'))
                    self.encodings.append(record)
                    self.vectors[key] = vector, record
                members.append(vector)
            means.append(yoloe.reduce_visual(members))
            vectors.extend(members)
        new = self.encodings[start:]
        cost = dict(_stage(new), encoded=len(new), reused=len(vectors) - len(new))
        arrays = dict(support_vectors=np.stack(vectors), class_embeddings=np.stack(means)[None])
        return arrays, cost


def same_inputs(previous, run):
    """The dataset recipe, ontology, all TRAIN masks and target pixels remain frozen."""
    def without_labels(data):
        hashes = {k: v for k, v in data['sha256'].items() if k not in ('source_coco', 'dataset')}
        return dict(data, sha256=hashes)

    if previous.get('rns_support') != run.get('rns_support'):
        return False
    if 'visual_support' not in run and 'rns_support' not in run:
        # S2 can also rescore a six-control batch, with the same dataset recipe.
        if 's2_grid' not in run:
            return False
        recipe = previous.get('s2_grid', {}).get('dataset_recipe_sha256')
        if recipe != run['s2_grid']['dataset_recipe_sha256']:
            old = previous['dataset_provenance']['sha256']
            if old['dataset'] != run['dataset_provenance']['sha256']['dataset']:
                return False
    return (previous.get('visual_support') == run.get('visual_support')
            and without_labels(previous['dataset_provenance']) ==
            without_labels(run['dataset_provenance']))


def copy_native(cache, folder, inventory, key):
    """Transfer a committed marker and object without opening a writable parent cache."""
    if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Invalid parent key')
    for name in (f'objects/{key}.npz', f'records/{key}.json'):
        destination = cache.root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = folder / 'cache' / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'Missing or non-regular native evidence: {source}')
        with source.open('rb') as src, destination.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        if sha256(destination) != inventory['cache/' + name]:
            raise ValueError('Native evidence changed during transfer')


def restore(cache, folder, saved):
    """Only copy verified model archives. Never open a writable Cache on the old run."""
    bindings = {}
    for unit in saved['unit_bindings'].values():
        bindings[unit['segmenter']] = unit
        for key in (unit['cache_key'], unit['detector_key']):
            if key is None:
                continue
            copy_native(cache, folder, saved['artifact_sha256'], key)
    return bindings


def restored_arrays(cache, key):
    marker = read_json(cache.root / 'records' / (key + '.json'))
    result = cache.get(marker['spec'])
    if result is None or result[1]['cache_key'] != key or result[1] != marker:
        raise ValueError('Cannot verify the previous native arrays')
    return result[0], marker['metadata']



def _box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return w * h / (area - w * h)


def _boundary_f1(target, box, accepted, valid):
    """Matched prompt only, including empty SAM3 returns as boundary misses."""
    import cv2

    if not box['accepted_masks']:
        return 0.
    x0, y0, x1, y1 = box['xyxy']
    start, end = box['mask_bytes']
    packed = accepted[start:end].reshape(box['accepted_masks'], -1)
    pixels = (y1 - y0) * (x1 - x0)
    roi = np.unpackbits(np.bitwise_or.reduce(packed), count=pixels)
    prediction = np.zeros_like(target)
    prediction[y0:y1, x0:x1] = roi.reshape(y1 - y0, x1 - x0)
    kernel = np.ones((3, 3), np.uint8)

    def boundary(mask):
        m = (mask & valid).astype(np.uint8)
        return m - cv2.erode(m, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    reference, found = boundary(target), boundary(prediction)
    if not found.any():
        return 0.
    precision = float((found & cv2.dilate(reference, kernel)).sum() / found.sum())
    recall = float((reference & cv2.dilate(found, kernel)).sum() / reference.sum())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.


def instance_metrics(data, key, frame, rows, prompts, accepted):
    """Only explicit, complete instance references qualify. Never infer objects from bits."""
    from facade_change.segmentation.data import rasterize_annotations

    valid = frame['valid']
    for row in rows:
        reason = row['status'] if row['status'] != 'evaluated' else 'no verified instances'
        row.update(object_recall=None, boundary_f1=None, object_recall_reason=reason,
                   boundary_reason=reason)
        if row['status'] != 'evaluated' or not row['positive_pixels']:
            continue
        annotations = [a for a in data.annotations_by_image[key]
                       if a['category_id'] == row['class_id']]
        field = 'id' if data.config.get('annotation_unit') == 'instance' else 'instance_id'
        ids = [a.get(field) for a in annotations]
        if (not ids or any(type(i) not in (int, str) or not str(i).strip() for i in ids)
                or len(set(ids)) != len(ids) or any(a.get('iscrowd') for a in annotations)):
            continue
        boxes = [b for b in prompts['boxes'] if b['class_id'] == row['class_id']]
        candidates, eligible = [], 0
        for index, annotation in enumerate(annotations):
            mask = rasterize_annotations([annotation], *valid.shape, data.category_to_channel)
            y, x = np.where((mask != 0) & valid)
            if not len(y):
                continue
            eligible += 1
            bounds = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
            for proposal, box in enumerate(boxes):
                iou = _box_iou(bounds, box['xyxy'])
                if iou >= .5:
                    candidates.append((-iou, index, proposal))
        reference_ids, selected, matches = set(), set(), []
        for negative_iou, index, proposal in sorted(candidates):
            if index in reference_ids or proposal in selected:
                continue
            reference_ids.add(index)
            selected.add(proposal)
            mask = rasterize_annotations([annotations[index]], *valid.shape,
                                         data.category_to_channel)
            score = _boundary_f1(mask != 0, boxes[proposal], accepted, valid)
            matches.append(dict(instance_id=ids[index], class_box_index=proposal,
                                box_iou=-negative_iou, boundary_f1=score))
        if not eligible:
            continue
        row.update(reference_instances=eligible, matched_boxes=matches,
                   object_recall=len(matches) / eligible, object_recall_reason=None,
                   boundary_f1=(sum(m['boundary_f1'] for m in matches) / len(matches)
                                if matches else None),
                   boundary_reason=None if matches else 'no matched class box')


def _stage(entries, prefix=''):
    times = [a[prefix + 'elapsed_seconds'] for a in entries
             if a.get(prefix + 'elapsed_seconds') is not None]
    peaks = [a[prefix + 'peak_memory_bytes'] for a in entries
             if a.get(prefix + 'peak_memory_bytes') is not None]
    return dict(measured=len(times), elapsed_seconds=sum(times) if times else None,
                peak_memory_bytes=max(peaks, default=None))


def _cost(frames, name, forwards):
    attempts = [f['methods'][name] for f in frames]
    fresh = [a for a in attempts if not a.get('reused') and not a.get('native_reused')]
    # The batch-local bank also sees partial attempts and reuses across modes.
    encoded = [r for r in forwards if r['mode'] == name]
    reused = sum(r['reused_by'].get(name, 0) for r in forwards)
    return dict(reused_frames=len(attempts) - len(fresh),
                support=dict(_stage(encoded), encoded=len(encoded), reused=reused),
                detector=_stage(fresh, 'detector_'),
                sam3=dict(_stage(fresh), prompts=sum(a.get('selected_proposals', 0)
                                                    for a in fresh)))


def comparison(run, frames, rows, methods):
    """Join verified frame/class keys. A missing side has no count or score."""
    from itertools import combinations

    fields = ('status', 'unit_id', 'positive_pixels', 'gt_positive_pixels_reached',
              'covered_pixels', 'covered_known_pixels', 'pixel_reach', 'fn_inside_boxes',
              'fn_outside_boxes', 'tp', 'fp', 'fn', 'f1', 'iou', 'object_recall', 'boundary_f1',
              'object_recall_reason', 'boundary_reason', 'undefined_metrics')
    index = {(r['image_id'], r['class_id'], r['segmenter']): r for r in rows
             if r['segmenter'] in methods}
    exact, joined = [], []
    for frame in frames:
        key = frame['image_id']
        for category in run['categories']:
            cid = category['id']
            sides, evaluated, deltas = {}, {}, []
            for name in methods:
                r = index.get((key, cid, name))
                if r is None:
                    result = frame['methods'][name]
                    sides[name] = dict(status=result['status'], reason=result.get('reason'))
                    continue
                sides[name] = {k: r.get(k) for k in fields}
                if r['status'] == 'evaluated':
                    evaluated[name] = r
            for left, right in combinations(evaluated, 2):
                a, b = evaluated[left], evaluated[right]
                difference = dict(left=left, right=right)
                for k in ('pixel_reach', 'covered_pixels', 'fn_inside_boxes', 'fn_outside_boxes',
                          'f1', 'iou', 'object_recall'):
                    difference['delta_' + k] = None if None in (a[k], b[k]) else b[k] - a[k]
                deltas.append(difference)
            complete = len(evaluated) == len(methods) and frame['status'] == 'completed'
            if complete:
                exact.extend(evaluated.values())
            joined.append(dict(image_id=key, building_id=frame['building_id'], class_id=cid,
                               class_name=category['name'], modes=sides, paired_differences=deltas,
                               exact=complete))
    plan = run['visual_support']
    active = {methods[0]: [c['category_id'] for c in plan['resolved']['classes']]}
    active.update({k: v['active_class_ids'] for k, v in plan['modes'].items()})
    different = any(v != active[methods[0]] for v in active.values())
    return dict(support=plan, side_by_side=joined, exact_frame_classes=len(exact) // len(methods),
                active_class_ids=active, class_sets_differ=different,
                support_forwards=run['support_forwards'],
                matching='classwise native box IoU >= 0.50, greedy -IoU, annotation, prompt',
                boundary='matched prompt union, known inner boundaries, Chebyshev <= 1 native px',
                cost={name: _cost(frames, name, run['support_forwards'])
                      for name in methods}), exact
