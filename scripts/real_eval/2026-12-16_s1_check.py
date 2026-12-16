"""S1 single-frame CPU checks. No worker, dataset, model or checkpoint loader."""
from __future__ import annotations

import importlib
from pathlib import Path
import time

import numpy as np

from facade_change.methods.dinov2 import _source_provenance
from facade_change.segmentation.data import rasterize_annotations
from facade_change.semantic_training import audit_semantic_leakage
from . import semantic_adapters as adapters
from . import semantic_report as report
from . import semantic_worker as worker
from .robustness_common import atomic_json, digest, read_json, sha256
from .semantic_cache import hash_array
from .semantic_config import inspect_stock_root
from .semantic_geometry import regions, semantic_prediction, stitch


VERSION = '2026-12-16-s1-check-v2'
DINO = 'dino_semantic'
SCORES = {
    DINO: 'independent_sigmoid',
    'stock_maskclip': 'vocabulary_softmax_uncalibrated',
    'stock_lposs': 'vocabulary_softmax_uncalibrated',
    'finetuned_maskclip': 'native_exclusive_probability',
    'sam3': 'max_instance_score_times_mask_probability',
}

# Plan slots are not model registrations. Two slots can refer to one check.
PLAN = (
    (0, 'Current single-frame head', DINO, 'fixed', 'Identity needs the original training run'),
    (1, 'DINOv2 linear', DINO, 'fixed', 'Frozen ViT-S/14, last four maps, BN + 1x1, sigmoid'),
    (2, 'DINOv2 CNN', None, 'fixed', 'No separate convolutional decoder'),
    (3, 'DINOv2 LoRA', None, 'fixed', 'No LoRA adapter or recipe'),
    (4, 'MaskCLIP', 'stock_maskclip', 'text', 'Stock cosine scores, vocabulary competition'),
    (4, 'Legacy MaskCLIP', 'finetuned_maskclip', 'fixed', 'Legacy vocabulary, CUDA, no LPOSS graph'),
    (5, 'LPOSS', 'stock_lposs', 'text', 'Stock graph propagation requires local CLIP and DINO'),
    (6, 'Adapted LPOSS component', None, 'fixed', 'Legacy MaskCLIP alone cannot verify LPOSS adaptation'),
    (7, 'SAM3', 'sam3', 'text', 'Independent text queries, instance score times mask probability'),
    (8, 'RNS + SAM 2.1', None, 'few_shot', 'No original Retrieve and Segment implementation'),
    (8, 'RNS + SAM3', None, 'few_shot', 'No SAM3 replacement in RNS'),
    (9, 'YOLOE → SAM3', None, 'predicted_box', 'No YOLOE or box bridge to SAM3'),
    (10, 'Multiple heads', None, 'fixed', 'Multiple channels of a linear head are not separate heads'),
    (11, 'LPOSS → SAM3', None, 'predicted_component', 'No component bridge to SAM3'),
    (12, 'GLA-CLIP', None, 'text', 'No GLA-CLIP adapter'),
    (13, 'Selective grid refinement', None, 'grid_disagreement', 'No selective refinement policy'),
    (13, 'RNS support selection', None, 'few_shot', 'No RNS support selector'),
)


def _recipe(root, checkpoint, files):
    """Check just the saved run/config and byte bindings, never torch.load."""
    record = read_json(root / 'run.json')
    config = read_json(root / 'config.json')
    if (not str(record.get('status', '')).startswith('completed')
            or not isinstance(config, dict) or not config or record.get('config') != config):
        raise ValueError('training_run must be complete and agree with config.json')
    for key in ('config.json', checkpoint):
        relative = Path(files[key]['path']).relative_to(root).as_posix()
        if record.get('artifact_sha256', {}).get(relative) != files[key]['sha256']:
            raise ValueError(f'Training artifact hash mismatch: {relative}')
    return record, config


def _dino_origin(checked, confidence):
    cfg, files = checked['config'], checked['files']
    root = Path(cfg['training_run'])
    run, config = _recipe(root, 'best.pth', files)
    if (run.get('kind') != 'dino_semantic_training'
            or run['status'] not in ('completed_smoke', 'completed_exploratory')
            or run['artifact_sha256'].get('summary.json') != files['summary.json']['sha256']):
        raise ValueError('DINO training_run kind, status or summary.json hash mismatch')
    scorer = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
    categories, mapping = scorer._category_mapping(config, cfg.get('expected_categories'))
    report._ontology(categories, mapping)
    model = run['model']
    if not (Path(config['source_root']).expanduser() / 'hubconf.py').is_file():
        raise ValueError('Missing DINOv2 hubconf.py')
    source = _source_provenance(config['source_root'])['python_tree_sha256']
    if (model['checkpoint']['sha256'] != files['backbone']['sha256']
            or model['sources']['python_tree_sha256'] != source
            or model['num_classes'] != len(categories)):
        raise ValueError('DINO backbone, source or channel count differs from training')
    if (model.get('backbone') != 'dinov2_vits14' or model.get('backbone_frozen') is not True
            or model.get('head') != 'BatchNorm2d + Conv2d(kernel_size=1)'):
        raise ValueError('Unverified DINOv2 linear head in training_run')
    # Never open the prepared dataset to guess crop defaults.
    spatial = {key: cfg.get(key) for key in ('crop_size', 'crop_stride')}
    size, stride = spatial['crop_size'], spatial['crop_stride']
    if any(v is not None and (type(v) is not int or v < 1) for v in spatial.values()) or (
            size and stride and stride > size):
        raise ValueError('Invalid crop_size/crop_stride')
    same = None
    processing = ('features', 'input_preparation', 'output_preparation', 'prediction')
    if size and stride and all(model.get(k) for k in processing):
        same = (confidence == .5
                and model['features'] == 'last_four_normalized_intermediate_patch_maps'
                and model['prediction'] == 'independent sigmoid probabilities; fixed threshold 0.5'
                and model['input_preparation'] == (
                    'ImageNet normalization; bottom/right reflect padding to 14 '
                    '(replicate for tiny dimensions)')
                and model['output_preparation'] == 'bilinear logits to padded RGB grid, then remove padding')
    return dict(training_status=run['status'], model=model, categories=categories,
                category_to_channel=mapping, ontology_sha256=digest([categories, mapping]),
                class_names=[c['name'] for c in categories], **spatial,
                spatial_protocol='edge-padded RGB crops; midpoint ownership; native logits then sigmoid',
                same_as_s1_1=same, comparison_scope='same training_run and explicit crops, metadata only',
                dataset_sha256=config.get('dataset_provenance', {}).get('sha256'))


def _inspect(spec, kind, config, variants, vocabulary_key):
    """Keep the original preflight evidence even if further S1 checks fail."""
    result = dict(status='unavailable', reason=None, weights_loaded=False,
                  compatible=None, worker_packages_checked=False, features=None,
                  implementation_version=adapters.VERSION, score_kind=SCORES.get(kind))
    if kind not in adapters.KINDS:
        return dict(result, status='not_implemented', reason=f'Unregistered adapter {kind!r}')
    try:
        result['variants'] = variants(spec)
        if kind in (DINO, 'finetuned_maskclip') and result['variants'] != ['fixed']:
            raise ValueError('Fixed heads cannot add runtime vocabulary variants')
        confidence = spec.get('confidence', config.get('semantic', {}).get('confidence', .25))
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError('Invalid semantic confidence')
        result['confidence'] = confidence
        required = {DINO: ('training_run',), 'sam3': ('checkpoint',),
                    'finetuned_maskclip': ('source_root', 'checkpoint'),
                    'stock_maskclip': ('source_root', 'clip_checkpoint'),
                    'stock_lposs': ('source_root', 'clip_checkpoint', 'dino_source_root', 'dino_checkpoint')}
        for field in required[kind]:
            if not isinstance(spec.get(field), str) or not spec[field].strip():
                raise ValueError(f'Missing local path: {field}')
        checked = adapters.preflight(spec)
        result['preflight'] = checked
        if not checked['ok']:
            # resolve(strict=True) may name only the first absent ancestor.
            paths = ', '.join(f'{key}={spec[key]}' for key in required[kind])
            return dict(result, reason=paths + ' — ' + ' '.join(checked['errors']))
        cfg, files = checked['config'], checked['files']
        if cfg.get('worker_python') and not Path(cfg['worker_python']).expanduser().is_file():
            raise ValueError(f"Missing worker_python: {cfg['worker_python']}")
        for field, info in files.items():
            if sha256(info['path']) != info['sha256']:
                raise ValueError(f'{field} hash changed during preflight')
        if kind == DINO:
            result['origin'] = _dino_origin(checked, confidence)
        elif kind == 'finetuned_maskclip':
            result.update(class_names=list(adapters.LEGACY_CLASSES), recipe_bound=None,
                          input_color_order=spec.get('input_color_order', 'bgr'))
            if spec.get('training_run'):
                root = Path(spec['training_run']).expanduser().resolve(strict=True)
                evidence = {k: adapters._file_info(root / k) for k in ('config.json', 'run.json')}
                _recipe(root, 'checkpoint', dict(evidence, checkpoint=files['checkpoint']))
                result.update(recipe_bound=True, recipe=evidence)
        else:
            if kind.startswith('stock_'):
                scale = cfg.get('softmax_scale', 100.)
                if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
                    raise ValueError('Invalid stock softmax_scale')
                result['softmax_scale'] = scale
                missing = inspect_stock_root(cfg['source_root'], cfg['model_config'])['missing']
                if missing:
                    raise ValueError(f"Missing stock source: {missing[0]['path']}")
                if kind == 'stock_lposs':
                    hubconf = Path(cfg['dino_source_root']) / 'hubconf.py'
                    if not hubconf.is_file():
                        raise ValueError(f'Missing DINO source: {hubconf}')
            if checked.get('package_check'):
                return dict(result, status='registered', reason=checked['package_check'])
            if kind == 'sam3':
                root = Path(checked['sources']['sam3']['root'])
                package = root / 'sam3' if cfg.get('source_root') else root
                for path in ('model_builder.py', 'model/sam3_image_processor.py'):
                    if not (package / path).is_file():
                        raise ValueError(f'Missing SAM3 source: {package / path}')
                result['bpe_checked'] = 'bpe' in files
            result['vocabularies'] = {}
            for variant in result['variants']:
                key = vocabulary_key(variant)
                vocab = config.get('vocabularies', {}).get(key)
                if not vocab:
                    return dict(result, status='registered', reason=f'Unverified vocabulary: {key}')
                rows = adapters._vocabulary(vocab)
                result['vocabularies'][key] = dict(sha256=digest(rows),
                                                    class_names=[r['name'] for r in rows])
        result['status'] = 'resources_checked'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        result['reason'] = f'{type(error).__name__}: {error}'
    return result


def inventory(config, variants, vocabulary_key):
    checks, blocked, rows, canonical = {}, {}, [], {}
    for name, spec in config.get('segmenters', {}).items():
        spec = spec if isinstance(spec, dict) else {}
        kind = spec.get('kind', spec.get('adapter'))
        if not isinstance(kind, str):
            kind = None
        kind = DINO if kind == 'semantic_dino' else kind
        normalized = dict(spec, kind=kind)
        key = digest(normalized)
        if key in canonical:
            original = canonical[key]
            check = dict(checks[original], alias_of=original, elapsed_seconds=None)
        else:
            started = time.monotonic()
            check = _inspect(normalized, kind, config, variants, vocabulary_key)
            check.update(kind=kind, elapsed_seconds=time.monotonic() - started)
            canonical[key] = name
        checks[name] = check
        if check['status'] != 'resources_checked':
            blocked[name] = check['reason']
    for number, method, kind, prompt, limitation in PLAN:
        matches = {k: v for k, v in checks.items()
                   if kind and v['kind'] == kind and 'alias_of' not in v}
        registered = kind in adapters.KINDS
        default = dict(status='registered' if registered else 'not_implemented',
                       reason='No segmenter configured' if registered else limitation)
        for name, check in (matches or {None: default}).items():
            control = None
            if number == 13:
                control = ('same RNS pool, selector off' if prompt == 'few_shot'
                           else 'same grids, selective refinement off')
            same = check.get('origin', {}).get('same_as_s1_1') if number == 0 else None
            rows.append(dict(plan=f'S1.{number}', method=method, segmenter=name,
                             kind=kind, registered=registered, prompt=prompt,
                             zero_shot=prompt == 'text' if registered else None,
                             status=check['status'], reason=check['reason'], limitation=limitation,
                             score_kind=SCORES.get(kind), confidence=check.get('confidence'),
                             test_time_adaptation=False if registered else None,
                             same_as_s1_1=same, control=control, scientific_result=None))
    return dict(segmenters=checks, blocked=blocked, availability=rows, inference_performed=False,
                training_fractions=[.25, .5, 1.], training_performed=False)


def support_plan(pool, expected_sha256, targets=()):
    """Audit an ordered TRAIN metadata pool. Never read or duplicate examples."""
    if digest(pool) != expected_sha256:
        raise ValueError('TRAIN pool changed')
    targets = tuple(targets)
    if not audit_semantic_leakage({'images': [*targets, *pool]})['physical_disjointness_verified']:
        raise ValueError('Support examples need reviewed, distinct TRAIN identities')
    if any(row.get('split') != 'train' or row.get('image_id') is None for row in pool):
        raise ValueError('Only TRAIN examples are allowed')
    owners = {}

    def checked_group(row):
        # building_id is the reviewed physical group, including approved aliases.
        group = str(row['building_id']).strip().casefold()
        for key in ('sha256', 'image_id', 'building_id'):
            for value in (row.get(key), row.get('source_' + key)):
                if value is not None:
                    identity = key, str(value).strip().casefold()
                    if owners.setdefault(identity, group) != group:
                        raise ValueError(f'Conflicting physical groups for {key}')
        return group

    query_groups = {checked_group(row) for row in targets}
    buildings = {}
    for row in pool:
        buildings.setdefault(checked_group(row), row['image_id'])
    training = list(buildings)
    eligible = [image_id for group, image_id in buildings.items() if group not in query_groups]
    available = len(eligible)
    return dict(pool_sha256=expected_sha256, available=available,
                few_shot=[dict(requested=k, selected=eligible[:k],
                               status='available' if available >= k else 'insufficient')
                          for k in (1, 5)],
                training_buildings={str(p): training[:(len(training) * p + 99) // 100]
                                    for p in (25, 50, 100)})


def synthetic_config():
    # The fixture export and predictor's output declaration have separate owners.
    pool = [dict(building_id=f'train-{i}', image_id=i, view_id=f'view-{i}',
                 sha256=hash_array(np.full((8, 12, 3), i, np.uint8)),
                 split='train', metadata_status='reviewed') for i in range(3, 7)]
    return dict(schema_version=1, version=VERSION, seed=0,
                support_pool=pool, pool_sha256=digest(pool),
                categories=[dict(id=17, name='ELEMENT'), dict(id=42, name='DEFECT')],
                category_to_channel=[dict(category_id=17, channel=0), dict(category_id=42, channel=1)],
                head=[dict(category_id=17, name='ELEMENT', head='state', channel=0),
                      dict(category_id=42, name='DEFECT', head='state', channel=1)],
                score_kind='independent_probabilities', confidence=.5,
                prompts=[dict(mode='fixed'), dict(mode='lposs_component', text='surface detail'),
                         dict(mode='ovd_box', text='surface detail'), dict(mode='ovd_box', text='absent')])


def _fixture(config):
    """Separate ordered D control. Only the later observation enters S1."""
    categories = report._ontology(config['categories'], config['category_to_channel'])
    channels = {row['id']: i for i, row in enumerate(categories)}
    reference = np.zeros((8, 12, 3), np.uint8)
    reference[1, 2] = 127
    rgb = reference.copy()
    rgb[2:4, 6:8] = 255
    rgb[3, 6] = 0
    rgb[4, 4] = 255

    def rectangle(category, x, y, w, h, crowd=False):
        polygon = [x, y, x + w, y, x + w, y + h, x, y + h]
        return dict(category_id=category, segmentation=[polygon], iscrowd=int(crowd))

    common = [rectangle(17, 0, 0, 12, 8), rectangle(42, 2, 1, 1, 1),
              rectangle(17, 1, 1, 1, 1, crowd=True)]
    before = rasterize_annotations(common, 8, 12, channels)
    packed = rasterize_annotations(common + [rectangle(42, 6, 2, 2, 2)], 8, 12, channels)
    geometry = np.ones(packed.shape, bool)
    geometry[:, -1] = False
    visible = np.ones_like(geometry)
    visible[2:4, 7:9] = False
    return dict(reference=reference, reference_bits=before, rgb=rgb, packed=packed,
                geometry=geometry, visible=visible, reference_geometry=geometry.copy(),
                reference_visible=visible.copy(), source_to_reference=np.eye(3))


def _response(scores, **extras):
    # This simulated head is fixed before any targets are evaluated.
    return dict(scores=scores, class_names=['ELEMENT', 'DEFECT'],
                score_kind='independent_probabilities', extra_arrays=extras)


def direct(rgb, prompt):
    """Scripted response to the gray marker and multi-pixel bright component."""
    scores = np.zeros((2, *rgb.shape[:2]), np.float32)
    scores[0] = .9
    scores[1, rgb[..., 0] == 127] = .8
    for x0, y0, x1, y1 in regions(rgb[..., 0] == 255, min_area=2, min_size=1, padding=0):
        scores[1, y0:y1, x0:x1] = .8
    return _response(scores)


def _ovd(rgb, text):
    """Toy detector. Half-open XYXY coordinates on a twice finer grid."""
    if text == 'absent':
        return []
    boxes = []
    for value in (127, 255):
        y, x = np.where(rgb[..., 0] == value)
        if x.size:
            boxes.append([2 * int(x.min()), 2 * int(y.min()),
                          2 * int(x.max() + 1), 2 * int(y.max() + 1)])
    return boxes


def _refine(crop, component):
    """Fake segmenter conditioned on a predicted component or a detector crop."""
    foreground = crop[..., 0] > 0
    if component is not None:
        foreground &= component
    masks = np.stack([foreground, foreground & (crop[..., 0] == 255)])
    return masks.astype(np.float32) * np.array([.9, .8], np.float32)[:, None, None], masks


def proposals(rgb, prompt):
    shape = rgb.shape[:2]
    extra, component = {}, None
    if prompt['mode'] == 'lposs_component':
        # Mock propagated similarities, including the competing vocabulary item.
        raw = np.stack([rgb[..., 0] / 255., np.full(shape, .25)])
        softmax = adapters.softmax_scores(raw, scale=10.)
        component = softmax[0] > softmax[1]
        boxes = regions(component, min_area=1, padding=0, min_size=1)
        extra.update(component=component, proposal_scores=softmax)
    else:
        fine = np.asarray(_ovd(rgb, prompt['text']))
        if fine.size and (fine.ndim != 2 or fine.shape[1] != 4 or fine.dtype.kind not in 'iu'
                          or np.any(fine[:, :2] < 0) or np.any(fine[:, :2] >= fine[:, 2:])
                          or np.any(fine[:, 2:] > [shape[1] * 2, shape[0] * 2])):
            raise ValueError('Invalid predicted XYXY on detector grid')
        fine = fine.astype(np.int32).reshape(-1, 4)
        extra['detector_boxes'] = fine
        # Round outwards to keep every hit at a half-open crop edge.
        boxes = ((fine + [0, 0, 1, 1]) // 2).tolist()
    parts = []
    for x0, y0, x1, y1 in boxes:
        roi = np.s_[y0:y1, x0:x1]
        masks = _refine(rgb[roi], None if component is None else component[roi])
        parts.append(((x0, y0, x1, y1), *masks))
    scores, refined, covered = stitch(parts, shape, channels=2)
    extra.update(boxes=np.asarray(boxes, np.int32).reshape(-1, 4), refined=refined)
    return dict(_response(scores, **extra), covered=covered)


def state(rgb, prompt, predictor, config, rgb_sha256):
    """Keep evaluator inputs out of the callback and check its native contract."""
    worker.validate_rgb(rgb)
    if hash_array(rgb) != rgb_sha256:
        raise ValueError('Source RGB hash mismatch')
    if config['version'] != VERSION or prompt not in config['prompts']:
        raise ValueError('Unknown method version or undeclared prompt')
    mode = prompt.get('mode')
    if mode == 'fixed':
        if set(prompt) != {'mode'}:
            raise ValueError('Fixed heads receive no runtime labels or prompts')
    elif (mode not in ('lposs_component', 'ovd_box') or set(prompt) != {'mode', 'text'}
          or not isinstance(prompt['text'], str) or not prompt['text'].strip()):
        raise ValueError('Only declared text is allowed, no GT boxes or examples')
    shape = rgb.shape[:2]
    native = worker.validate_prediction(predictor(rgb.copy(), prompt.copy()), shape)
    if 'extra_arrays' not in native:
        raise ValueError('Missing extra_arrays')
    if native['score_kind'] != config['score_kind']:
        raise ValueError('Unexpected native score_kind')
    head = config['head']
    if (native['class_names'] != [item['name'] for item in head]
            or any(type(item['channel']) is not int or item['channel'] != i
                   or not item.get('head') for i, item in enumerate(head))):
        raise ValueError('Native class order differs from declared head')
    covered = native.get('covered') if mode != 'fixed' else np.ones(shape, bool)
    if not isinstance(covered, np.ndarray) or covered.dtype != bool or covered.shape != shape:
        raise ValueError('Expected boolean covered on native grid')
    if native['scores'][:, ~covered].any():
        raise ValueError('Nonzero scores outside proposal coverage')
    variant = 'fixed' if mode == 'fixed' else 'domain'
    scores, predicted, names = semantic_prediction(native, [], variant, config['confidence'])
    predicted[:, ~covered] = False
    arrays = dict(scores=scores, predictions=predicted, covered=covered)
    arrays.update({worker.EXTRA_PREFIX + key: value for key, value in native['extra_arrays'].items()})
    features = native['extra_arrays'].get('features')
    if features is not None and (features.ndim != 3 or features.shape[1:] != shape):
        raise ValueError('Expected C,H,W features on the native RGB grid')
    return arrays, dict(class_names=names, score_kind=native['score_kind'], variant=variant,
                        prompt=prompt, head=head, implementation_version=config['version'],
                        rgb_sha256=rgb_sha256, test_time_adaptation=False,
                        features=dict(available=features is not None,
                                      shape=list(features.shape) if features is not None else None,
                                      grid='native_rgb' if features is not None else None))


def evaluate(arrays, metadata, frame, config, ontology_sha256):
    """Named projection onto this export only. Coverage never gates recall."""
    categories, mapping = config['categories'], config['category_to_channel']
    ordered = report._ontology(categories, mapping)
    if digest([categories, mapping]) != ontology_sha256:
        raise ValueError('Ontology hash mismatch')
    names = metadata['class_names']
    if hash_array(frame['rgb']) != metadata['rgb_sha256']:
        raise ValueError('Source RGB differs from prediction')
    if metadata['head'] != config['head'] or names != [item['name'] for item in config['head']]:
        raise ValueError('Native class order differs from declared head')
    for item in config['head']:
        # A name-only legacy vocabulary has its own channel order and extras.
        if item.get('category_id') is not None:
            i = item['channel']
            if (i >= len(ordered) or type(item['category_id']) is not int
                    or (ordered[i]['id'], ordered[i]['name']) != (item['category_id'], item['name'])):
                raise ValueError('Head category ID/name/channel mismatch')
    shape = frame['rgb'].shape[:2]
    for key in ('visible', 'geometry'):
        mask = frame[key]
        if mask.dtype != bool or mask.shape != shape:
            raise ValueError(f'Invalid native {key} mask')
    support = frame['geometry'] & frame['visible']
    rows = report.segmentation_metrics(arrays['scores'], arrays['predictions'], names,
                                       frame['packed'], support, categories, mapping)
    return rows, dict(support=support, valid=support & (frame['packed'] != 0))


def _diagnostic(frame, hashes):
    group = dict(building_id='synthetic-house', view_id='front', split='val')
    images = [dict(group, image_id=i, observed_at=date, available_at=None,
                   source=key, sha256=hashes[key], metadata_status='reviewed')
              for i, date, key in [(1, '2020-01-01', 'reference'), (2, '2021-01-01', 'rgb')]]
    pair = dict(group, pair_id='diagnostic', reference_id=1, source_id=2)
    manifest = dict(images=images, pairs=[pair])
    if audit_semantic_leakage(manifest)['status'] != 'passed':
        raise ValueError('Inconsistent diagnostic identities')
    geometry = frame['reference_geometry'] & frame['geometry']
    visible = geometry & frame['reference_visible'] & frame['visible']
    known = visible & (frame['reference_bits'] != 0) & (frame['packed'] != 0)
    counts = [geometry.size, int(geometry.sum()), int(visible.sum()), int(known.sum())]
    if counts != [96, 88, 84, 83]:
        raise ValueError(f'D control support mismatch: {counts}')
    return dict(manifest, information_mode='retrospective', source='procedural RGB',
                dataset_sha256=digest(hashes), split_sha256=digest(group),
                pixels=dict(zip(('total', 'geometry', 'visible', 'known'), counts)),
                grid=dict(shape=list(geometry.shape), region=[0, 0, 12, 8],
                          axes='native [y,x], scores [c,y,x], RGB [y,x,c]',
                          boxes='half-open xyxy', source_to_reference='identity'))


def synthetic_check(out, cache, config, run):
    frame = _fixture(config)
    hashes = {key: hash_array(value) for key, value in frame.items()}
    ontology = digest([config['categories'], config['category_to_channel']])
    diagnostic = _diagnostic(frame, hashes)
    source = cache.put(dict(stage='diagnostic', schema=VERSION, arrays=hashes,
                            ontology_sha256=ontology), frame, diagnostic)
    run.update(dataset_provenance=diagnostic, input_cache_key=source['cache_key'],
               cache_root=str(cache.root), ontology_sha256=ontology, units=[])
    run['support_plan'] = support_plan(config['support_pool'], config['pool_sha256'], diagnostic['images'])
    metrics = []
    plan = {'fixed': 'S1.0', 'ovd_box': 'S1.9', 'lposs_component': 'S1.11'}
    for prompt in config['prompts']:
        fixed = prompt['mode'] == 'fixed'
        name = 'synthetic_direct' if fixed else 'synthetic_refine'
        started = time.monotonic()
        arrays, metadata = state(frame['rgb'], prompt, direct if fixed else proposals,
                                 config, hashes['rgb'])
        metadata.update(elapsed_seconds=time.monotonic() - started, init_seconds=None,
                        plan=plan[prompt['mode']], synthetic=True)
        if any(hash_array(frame[key]) != value for key, value in hashes.items()):
            raise ValueError('Diagnostic inputs changed')
        rows, support = evaluate(arrays, metadata, frame, config, ontology)
        arrays.update(support)
        if fixed and [[r['tp'], r['fp'], r['fn']] for r in rows] != [[83, 0, 0], [3, 0, 0]]:
            raise ValueError('S1.0 diagnostic counts mismatch')
        if not fixed:
            metadata.update(proposals=len(arrays['extra__boxes']),
                            proposal_origin=prompt['mode'], coordinates='native half-open xyxy')
            if prompt['mode'] == 'ovd_box':
                metadata['detector_grid'] = dict(shape=[16, 24], native_scale=.5)
            else:
                metadata['proposal_score_kind'] = 'vocabulary_softmax_uncalibrated'
                metadata['proposal_vocabulary'] = [prompt['text'], 'other']
                metadata['softmax_scale'] = 10.
        spec = dict(stage='evaluation', schema=VERSION, code=run['source_sha256'],
                    input_cache_key=source['cache_key'], rgb=hashes['rgb'], ontology_sha256=ontology,
                    segmenter=name, prompt=prompt, head=config['head'], confidence=config['confidence'],
                    score_kind=config['score_kind'], seed=config['seed'])
        saved = cache.put(spec, arrays, metadata)
        context = dict(run_id=run['run_id'], config_revision=run['config_revision'],
                       kind='segmentation', split='val', building_id=diagnostic['images'][1]['building_id'],
                       sequence_id=diagnostic['pairs'][0]['pair_id'], frame=1, image_id=2,
                       segmenter=name, variant=metadata['variant'], route=prompt['mode'],
                       mode='synthetic', point=prompt.get('text', 'fixed'))
        unit_id = saved['cache_key']
        record = dict(context, **metadata, unit_id=unit_id, cache_key=unit_id,
                      cache_artifact=str(cache.root / saved['artifact_path']),
                      artifact_sha256=saved['artifact_sha256'], metrics=rows, status='completed',
                      reason='no_proposals' if metadata.get('proposals') == 0 else None)
        atomic_json(out / 'units' / (unit_id + '.json'), record)
        run['units'].append(unit_id)
        run['records'] += 1
        metrics.extend(dict(context, unit_id=unit_id, **row) for row in rows)
    report._write_csv(out / 'per_unit.csv', metrics)
    atomic_json(out / 'metrics.json', report.aggregate_metrics(metrics))
