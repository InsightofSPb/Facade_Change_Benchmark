"""S1 CPU checks and comparisons on explicitly selected native images."""
from __future__ import annotations

from collections import defaultdict
import importlib
from itertools import combinations
from pathlib import Path
import time

import numpy as np

from facade_change.io import finish_record, new_directory, run_record
from facade_change.methods.dinov2 import _source_provenance
from facade_change.segmentation import HEAD_DESCRIPTIONS, feature_description, saved_recipe
from facade_change.segmentation.data import PreparedData, rasterize_annotations
from facade_change.segmentation.metrics import aggregate_metrics
from facade_change.semantic_training import audit_semantic_leakage
from . import semantic_adapters as adapters
from . import semantic_remote as remote
from . import semantic_report as report
from . import semantic_worker as worker
from .robustness_common import atomic_json, digest, read_json, sha256
from .robustness_run import _event
from .semantic_cache import Cache, hash_array
from .semantic_config import inspect_stock_root
from .semantic_geometry import regions, semantic_prediction, stitch


VERSION = '2026-12-16-s1-check-v2'
DINO = 'dino_semantic'
GLA = 'gla_clip'
DINO_PROCESSING = {
    'features': 'last_four_normalized_intermediate_patch_maps',
    'prediction': 'independent sigmoid probabilities; fixed threshold 0.5',
    'input_preparation': ('ImageNet normalization; bottom/right reflect padding to 14 '
                          '(replicate for tiny dimensions)'),
    'output_preparation': 'bilinear logits to padded RGB grid, then remove padding',
}
SCORES = {
    DINO: 'independent_sigmoid',
    GLA: adapters.gla_clip.SCORE,
    'stock_maskclip': 'vocabulary_softmax_uncalibrated',
    'stock_lposs': 'vocabulary_softmax_uncalibrated',
    'stock_lposs_plus': 'vocabulary_softmax_uncalibrated',
    **dict.fromkeys(adapters.FITTED_CLIP, 'independent_sigmoid'),
    'finetuned_maskclip': 'native_exclusive_probability',
    'sam3': 'max_instance_score_times_mask_probability',
}

# Plan slots are not model registrations. Two slots can refer to one check.
PLAN = (
    (0, 'Current single-frame head', DINO, 'fixed', 'Identity needs the original training run'),
    (1, 'DINOv2 linear', DINO, 'fixed', 'Frozen ViT-S/14, last four maps, BN + 1x1, sigmoid'),
    (2, 'DINOv2 CNN', DINO, 'fixed', 'Frozen ViT-S/14 with the trained CNN head'),
    (3, 'DINOv2 LoRA', DINO, 'fixed', 'Linear probe with trained Q/V adapters'),
    ('set', 'DINOv2 SET', DINO, 'fixed', 'Spectral tokens in every block'),
    ('spatial', 'DINOv2 spatial', DINO, 'fixed', 'Parameter-matched spatial tokens'),
    (4, 'MaskCLIP', 'stock_maskclip', 'text', 'Stock cosine scores, vocabulary competition'),
    (4, 'Legacy MaskCLIP', 'finetuned_maskclip', 'fixed', 'Legacy vocabulary, CUDA, no LPOSS graph'),
    (5, 'LPOSS', 'stock_lposs', 'text', 'Stock graph propagation requires local CLIP and DINO'),
    (5, 'LPOSS+', 'stock_lposs_plus', 'text', 'Patch graph and pixel refinement'),
    (6, 'MaskCLIP FT', 'maskclip_ft', 'fixed', 'Fitted visual projection, graph disabled'),
    (6, 'LPOSS FT', 'lposs_ft', 'fixed', 'Same fitted visual projection with the DINO graph'),
    (6, 'MaskCLIP FT Depth 1', 'maskclip_ft_depth1', 'fixed', 'Projection and last visual value block'),
    (6, 'LPOSS FT Depth 1', 'lposs_ft_depth1', 'fixed', 'Same Depth 1 weights with the DINO graph'),
    (7, 'SAM3', 'sam3', 'text', 'Independent text queries, instance score times mask probability'),
    (8, 'RNS + SAM 2.1', None, 'few_shot', 's1-compare-batch --rns-support, variant sam21'),
    (8, 'RNS + SAM3', None, 'few_shot', 's1-compare-batch --rns-support, project variant sam3'),
    (9, 'YOLOE → SAM3', 'yoloe', 'predicted_box', 's1-compare --refine-yoloe only'),
    (10, 'Multiple heads', None, 'fixed', 'Multiple channels of a linear head are not separate heads'),
    (11, 'LPOSS → SAM3', None, 'predicted_component', 's1-compare --refine-lposs only'),
    (12, 'GLA-CLIP', GLA, 'text', 's1-compare --include-gla-clip only, exclusive argmax'),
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
    recipe = saved_recipe(config)
    if (model.get('backbone') != 'dinov2_vits14' or model.get('backbone_frozen') is not True
            or model.get('architecture') != config.get('architecture')
            or model.get('head') != HEAD_DESCRIPTIONS[recipe['head']]):
        raise ValueError('Unverified DINOv2 architecture in training_run')
    plan = 'S1.3' if recipe['lora_rank'] else 'S1.2' if recipe['head'] == 'cnn' else 'S1.0'
    if recipe['head'] in ('set', 'spatial', 'set_m2f', 'spatial_m2f', 'linear_last', 'linear_spaced'):
        plan = 'S1.' + recipe['head']
    # Never open the prepared dataset to guess crop defaults.
    spatial = {key: cfg.get(key) for key in ('crop_size', 'crop_stride')}
    size, stride = spatial['crop_size'], spatial['crop_stride']
    if any(v is not None and (type(v) is not int or v < 1) for v in spatial.values()) or (
            size and stride and stride > size):
        raise ValueError('Invalid crop_size/crop_stride')
    same = None
    if plan != 'S1.0':
        same = False
    elif size and stride and all(model.get(k) for k in DINO_PROCESSING):
        same = confidence == .5 and all(model[k] == v for k, v in DINO_PROCESSING.items())
    return dict(training_status=run['status'], model=model, plan=plan, categories=categories,
                category_to_channel=mapping, ontology_sha256=digest([categories, mapping]),
                class_names=[c['name'] for c in categories], **spatial,
                spatial_protocol='edge-padded RGB crops; midpoint ownership; native logits then sigmoid',
                same_as_s1_1=same, comparison_scope='same training_run and explicit crops, metadata only',
                dataset_sha256=config.get('dataset_provenance', {}).get('sha256'))


def _inspect(spec, kind, config, variants, vocabulary_key, *, resolve=None):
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
        if kind == GLA:
            confidence = spec.get('confidence', 0.)
            if confidence != 0:
                raise ValueError('S1.12 requires no threshold (confidence=0)')
            spec = dict(spec, device=spec.get('device', config.get('device', 'cuda:0')))
            resolve = _resolve_worker
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError('Invalid semantic confidence')
        result['confidence'] = confidence
        required = {DINO: ('training_run',), 'sam3': ('checkpoint',),
                    GLA: adapters.gla_clip.PATHS,
                    'finetuned_maskclip': ('source_root', 'checkpoint'),
                    'stock_maskclip': ('source_root', 'clip_checkpoint'),
                    'stock_lposs': ('source_root', 'clip_checkpoint', 'dino_source_root', 'dino_checkpoint')}
        required['stock_lposs_plus'] = required['stock_lposs']
        for fitted in adapters.FITTED_CLIP:
            stock = 'stock_lposs' if fitted.startswith('lposs') else 'stock_maskclip'
            required[fitted] = (*required[stock], 'training_run')
        for field in required[kind]:
            if not isinstance(spec.get(field), str) or not spec[field].strip():
                raise ValueError(f'Missing local path: {field}')
        checked = (resolve or adapters.preflight)(spec)
        result['preflight'] = checked
        if not checked['ok']:
            # resolve(strict=True) may name only the first absent ancestor.
            paths = ', '.join(f'{key}={spec[key]}' for key in required[kind])
            return dict(result, reason=paths + ' — ' + ' '.join(checked['errors']))
        cfg, files = checked['config'], checked['files']
        if cfg.get('worker_python') and not Path(cfg['worker_python']).expanduser().is_file():
            raise ValueError(f"Missing worker_python: {cfg['worker_python']}")
        if kind == GLA and not Path(cfg['worker_python']).samefile(files['worker_python']['path']):
            raise ValueError('Unexpected GLA-CLIP interpreter')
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
            if kind in adapters.CLIP_MODES:
                scale = cfg.get('softmax_scale', 100.)
                if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
                    raise ValueError('Invalid stock softmax_scale')
                result['softmax_scale'] = scale
                missing = inspect_stock_root(cfg['source_root'], cfg['model_config'])['missing']
                if missing:
                    raise ValueError(f"Missing stock source: {missing[0]['path']}")
                if adapters.CLIP_MODES[kind] != 'maskclip_raw':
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
                if kind == GLA:
                    _, texts, channels = adapters.gla_clip.queries(rows)
                    result.update(prompt_texts=texts, query_channels=channels,
                                  worker_packages_checked=True)
        result['status'] = 'resources_checked'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        result['reason'] = f'{type(error).__name__}: {error}'
    return result


def _yoloe_check(config):
    """Check only the optional detector, in its own interpreter, without a model call."""
    result = dict(status='unavailable', reason=None, compatible=None, weights_loaded=False)
    try:
        spec = config.get('detectors', {}).get('yoloe')
        if not isinstance(spec, dict):
            raise ValueError('Missing detectors.yoloe with local model and text resources')
        options = dict(spec)
        confidence = options.pop('confidence', None)
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError('Set detectors.yoloe.confidence explicitly in [0,1]')
        required = {'worker_python', 'source_root', 'checkpoint', 'text_checkpoint'}
        if set(options) - required - {'device', 'worker_timeout'}:
            raise ValueError('Unexpected detectors.yoloe options')
        for key in sorted(required):
            if not isinstance(options.get(key), str) or not options[key].strip():
                raise ValueError(f'Missing local detectors.yoloe.{key}')
        options.setdefault('device', config.get('device', 'cuda:0'))
        vocabulary = adapters._vocabulary(config['vocabularies']['domain'])
        texts, channels = adapters.yoloe.queries(vocabulary)
        result.update(confidence=confidence, prompts=texts, prompt_channels=channels,
                      vocabulary_sha256=digest(vocabulary))
        checked = remote.preflight_remote(dict(options, kind='yoloe'))
        result['preflight'] = checked
        if not checked['ok']:
            raise ValueError(' '.join(checked['errors']))
        result.update(status='resources_checked')
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, AttributeError) as error:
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
    detectors = {}
    if isinstance(config.get('detectors'), dict) and 'yoloe' in config['detectors']:
        detectors['yoloe'] = _yoloe_check(config)
        if detectors['yoloe']['reason']:
            blocked['yoloe'] = detectors['yoloe']['reason']
    for number, method, kind, prompt, limitation in PLAN:
        matches = {k: v for k, v in checks.items()
                   if kind and v['kind'] == kind and 'alias_of' not in v}
        if kind == DINO:
            slot = 'S1.0' if number == 1 else f'S1.{number}'
            matches = {k: v for k, v in matches.items()
                       if v.get('origin', {}).get('plan', 'S1.0') == slot}
        registered = kind in adapters.KINDS
        default = dict(status='registered' if registered else 'not_implemented',
                       reason='No segmenter configured' if registered else limitation)
        if number in (9, 11, 12) or kind in (*adapters.FITTED_CLIP, 'stock_lposs_plus'):
            default['status'] = 'opt_in'
        if number == 9:
            # Detector preflight is separate from the segmentation adapter registry.
            matches, registered = {}, True
            default = detectors.get('yoloe', default)
        for name, check in (matches or {None: default}).items():
            control = None
            if number == 13:
                control = ('same RNS pool, selector off' if prompt == 'few_shot'
                           else 'same grids, selective refinement off')
            same = check.get('origin', {}).get('same_as_s1_1') if number == 0 else None
            rows.append(dict(plan=f'S1.{number}', method=method, segmenter=name,
                             kind=kind, registered=registered, prompt=prompt,
                             zero_shot=prompt in ('text', 'predicted_box') if registered else None,
                             status=check['status'], reason=check['reason'], limitation=limitation,
                             score_kind=SCORES.get(kind), confidence=check.get('confidence'),
                             test_time_adaptation=False if registered else None,
                             same_as_s1_1=same, control=control, scientific_result=None))
    result = dict(segmenters=checks, blocked=blocked, availability=rows, inference_performed=False,
                  training_fractions=[.25, .5, 1.], training_performed=False)
    if detectors:
        result['detectors'] = detectors
    return result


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


# Only these standalone entries in a generated semantic config are eligible.
COMPARISON = (
    ('S1.0', 'dino_semantic', DINO),
    ('S1.5', 'lposs_stock', 'stock_lposs'),
    ('S1.12', GLA, GLA),  # Released before the shared SAM3 text/geometry worker.
    ('S1.7', 'sam3', 'sam3'),
)
REFINED = 'lposs_sam3'
YOLOE_REFINED = 'yoloe_sam3'
BATCH_METHODS = tuple(name for _, name, _ in COMPARISON) + (REFINED, YOLOE_REFINED)
visual = importlib.import_module('.2026-12-21_yoloe_visual', __package__)
rns = importlib.import_module('.2026-12-21_rns', __package__)
YOLOE_METHODS = (YOLOE_REFINED, *visual.MODES)
WORKER_OPTIONS = {
    GLA: set(adapters.gla_clip.PATHS) | {'dino_sha256'},
    DINO: {'training_run', 'batch_size', 'current_manifest', 'expected_categories', 'disable_set_ao',
           'crop_size', 'crop_stride'},
    **dict.fromkeys(adapters.CLIP_MODES, {'source_root', 'model_config', 'clip_checkpoint',
                    'dino_source_root', 'dino_checkpoint', 'cache_home', 'graph', 'softmax_scale',
                    'trust_checkpoint', 'training_run', 'dataset_sha256', 'tiling'}),
    'sam3': {'checkpoint', 'source_root', 'bpe_path', 'precision', 'confidence_threshold',
             'mask_threshold', 'trust_checkpoint'},
}


def _selected_id(data, split, requested):
    if split not in ('train', 'val') or not requested:
        raise ValueError('Select one TRAIN or VAL image ID')
    matches = [key for key in data.image_ids(split) if str(key) == requested]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one image ID {requested!r} in {split}')
    return matches[0]


def _validity_mask(filename, shape):
    path = Path(filename).expanduser().resolve(strict=True)
    identity = dict(path=str(path), sha256=sha256(path))
    mask = np.load(path, allow_pickle=False)
    if (not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != shape
            or sha256(path) != identity['sha256']):
        raise ValueError('Expected a stable boolean validity mask on the native RGB grid')
    return mask, identity


def _frame_arrays(data, image_id, filename, run):
    if getattr(data, 'coco_background', False):
        rgb, packed, opaque, known = data.supervised_image(image_id)
    else:
        rgb, packed, opaque = data.load_image(image_id)
        known = packed != 0
    worker.validate_rgb(rgb)
    report._grid(packed, opaque, len(data.categories))
    if packed.shape != rgb.shape[:2]:
        raise ValueError('Expected labels and opacity on the original RGB grid')
    support = opaque.copy()
    if filename is not None:
        mask, identity = _validity_mask(filename, support.shape)
        if run.get('validity_mask', identity) != identity:
            raise ValueError('Validity mask changed since batch selection')
        run['validity_mask'] = identity
        support &= mask
    return dict(rgb=rgb, opaque=opaque, packed=packed, support=support,
                valid=support & known)


def _bind_cache_evidence(run, record, owner=None):
    """Pin both halves of the original cache commit before another worker runs."""
    if 'batch_id' not in run:
        return
    key = record['cache_key']
    if record['artifact_path'] != f'objects/{key}.npz':
        raise ValueError(f'Unexpected cache artifact path for {key}')
    bindings = run['evidence_bindings']
    # The complete marker covers its key, path, spec and array descriptions.
    bindings[f'cache/records/{key}.json'] = dict(owner=owner, digest=digest(record))
    bindings[f'cache/objects/{key}.npz'] = dict(owner=owner, digest=record['artifact_sha256'])


def _publish_evidence(run, path, payload, owner):
    if 'batch_id' in run:
        run['evidence_bindings'][path.name] = dict(owner=owner, digest=digest(payload))
    atomic_json(path, payload)


def _selected_frame(selection, cache, run, data=None):
    split = selection['split']
    if data is None:
        data = PreparedData(selection['dataset'], splits=(split,),
                            coco_background=selection.get('coco_background', False))
    run['dataset_provenance'] = data.metadata
    image_id = _selected_id(data, split, selection['image_id'])
    image = data.images[image_id]
    mapping = data.metadata['category_to_channel']
    categories = report._ontology(data.categories, mapping)
    frame = _frame_arrays(data, image_id, selection['valid_mask'], run)
    known = frame['valid']
    hashes = {key: hash_array(value) for key, value in frame.items()}
    ontology = digest([categories, mapping])
    spec = dict(stage='s1_frame', arrays=hashes, ontology_sha256=ontology,
                split=split, image_id=image_id, dataset=data.metadata['sha256'])
    source = cache.put(spec, frame, dict(image=image, categories=categories,
                                         category_to_channel=mapping))
    _bind_cache_evidence(run, source)
    run.update(cache_root=str(cache.root), input_cache_key=source['cache_key'],
               image=image, rgb_sha256=hashes['rgb'], ontology_sha256=ontology,
               categories=categories, category_to_channel=mapping,
               grid=dict(shape=list(known.shape), coordinates='native RGB, no EXIF rotation',
                         pixels=known.size, known_pixels=int(known.sum()),
                         known_sha256=hashes['valid']))
    return frame


def _training_crops(checked):
    """Use only the training index bound by the recipe, or explicit local geometry."""
    cfg = checked['config']
    training = read_json(checked['files']['config.json']['path'])
    provenance = training.get('dataset_provenance', {})
    dataset = provenance.get('paths', {}).get('dataset') or training.get('dataset')
    checked['crop_sources'] = dict(crop_size='explicit', crop_stride='explicit')
    if dataset and Path(dataset).is_file():
        if sha256(dataset) != provenance.get('sha256', {}).get('dataset'):
            raise ValueError('Training dataset geometry hash mismatch')
        index = read_json(dataset)
        stride = index.get('crop_stride', index.get('stride'))
        for key, value in (('crop_size', index['crop_size']), ('crop_stride', stride)):
            if value is not None:
                if cfg.get(key, value) != value:
                    raise ValueError(f'{key} conflicts with the training dataset')
                cfg[key] = value
                checked['crop_sources'][key] = str(dataset)
    if any(cfg.get(key) is None for key in ('crop_size', 'crop_stride')):
        raise ValueError('Need bound training geometry or explicit crop_size and crop_stride')


def _resolve_worker(spec):
    """Resolve local assets in the designated interpreter, never pass evaluator options."""
    kind = spec['kind']
    allowed = WORKER_OPTIONS[kind] | {'kind', 'device', 'worker_python', 'worker_timeout'}
    unknown = set(spec) - allowed - {'name', 'description', 'variants', 'confidence'}
    if unknown:
        raise ValueError(f'Unexpected segmenter options: {sorted(unknown)}')
    options = {key: spec[key] for key in allowed if key in spec}
    if kind == 'sam3' and options.get('source_root') and not options.get('bpe_path'):
        root = Path(options['source_root']).expanduser().resolve(strict=True)
        options['bpe_path'] = str(root / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz')
    checked = remote.preflight_remote(options)
    if checked['ok'] and kind == DINO:
        _training_crops(checked)
    return checked


def _project_head(rows, categories):
    """Bind native channels to prepared bits before any predictor sees the RGB."""
    by_name = {c['name']: (index, c['id']) for index, c in enumerate(categories)}
    head = []
    for channel, row in enumerate(rows):
        name = row['name']
        if name not in by_name:
            raise ValueError(f'No exact prepared category for {name!r}')
        bit, category_id = by_name[name]
        for key in ('id', 'category_id'):
            if key in row and (type(row[key]) is not int or row[key] != category_id):
                raise ValueError(f'Conflicting {key}/name for {name!r}')
        head.append(dict(name=name, category_id=category_id, channel=channel,
                         prepared_channel=bit))
    return head


def _comparison_methods(selection):
    for row in COMPARISON:
        yield row
        if row[1] == 'lposs_stock':
            if selection.get('include_lposs_plus'):
                yield 'S1.5+', 'lposs_plus', 'stock_lposs_plus'
            if selection.get('lposs_ft_run') or selection.get('lposs_ft_depth1_run'):
                yield 'S1.4', 'maskclip_stock', 'stock_maskclip'
            for suffix in ('', '_depth1'):
                if selection.get(f'lposs_ft{suffix}_run'):
                    for method in ('maskclip_ft', 'lposs_ft'):
                        yield 'S1.6', method + suffix, method + suffix


def _clip_spec(config, kind, dataset):
    """Derive all controls from the same declared LPOSS assets and grid."""
    spec = config['segmenters'].get('lposs_stock')
    if not isinstance(spec, dict) or spec.get('kind') != 'stock_lposs':
        raise ValueError('Require segmenters.lposs_stock with kind=stock_lposs')
    selected = config['selection']
    if not (selected.get('lposs_ft_run') or selected.get('lposs_ft_depth1_run') or selected.get('include_lposs_plus')):
        return spec
    spec = dict(spec, kind=kind, tiling={'size': 512, 'stride': 384})
    if kind == 'stock_lposs_plus':
        spec['model_config'] = 'configs/stock_lposs_plus.yaml'
    if kind in adapters.FITTED_CLIP:
        run_key = 'lposs_ft_depth1_run' if kind.endswith('_depth1') else 'lposs_ft_run'
        spec.update(training_run=selected[run_key], dataset_sha256=dataset['sha256'],
                    confidence=.5, variants=['domain'])
    if adapters.CLIP_MODES[kind] == 'maskclip_raw':
        for field in ('dino_source_root', 'dino_checkpoint', 'graph', 'trust_checkpoint'):
            spec.pop(field, None)
    return spec


def _compare_preflight(config, categories, dataset, variants, vocabulary_key, *, methods=None):
    checks = {}
    if methods is None:
        methods = _comparison_methods(config['selection'])
    for plan, name, kind in methods:
        if kind == GLA and not config['selection'].get('include_gla_clip'):
            continue
        check = dict(plan=plan, kind=kind, status='unavailable')
        checks[name] = check
        try:
            spec = (_clip_spec(config, kind, dataset) if kind in adapters.CLIP_MODES
                    else config['segmenters'].get(name))
            if not isinstance(spec, dict) or spec.get('kind') != kind:
                raise ValueError(f'Require segmenters.{name} with kind={kind}')
            variant = 'fixed' if kind == DINO else 'domain'
            if variant not in variants(spec):
                raise ValueError(f'{name} does not declare {variant} mode')
            spec = dict(spec, variants=[variant])
            spec.setdefault('device', config.get('device', 'cpu' if kind == DINO else 'cuda:0'))
            if kind == DINO:
                if spec.get('confidence', .5) != .5:
                    raise ValueError('DINO comparison requires dino_semantic.confidence=0.5. '
                                     'Remove the override or set it to 0.5')
                declared = spec.get('current_manifest')
                manifest_sha = dataset['sha256']['manifest']
                if declared is not None and sha256(Path(declared).expanduser()) != manifest_sha:
                    raise ValueError('current_manifest SHA-256 differs from the selected dataset')
                spec.update(confidence=.5, current_manifest=dataset['paths']['manifest'])
            check.update(_inspect(spec, kind, config, variants, vocabulary_key,
                                  resolve=_resolve_worker))
            if check['status'] != 'resources_checked':
                continue
            if kind == DINO:
                checked = check['preflight']
                if checked['files']['current_manifest']['sha256'] != manifest_sha:
                    raise ValueError('current_manifest changed since frame selection')
                origin = check['origin']
                check['plan'] = origin['plan']
                recipe = saved_recipe(origin['model'])
                if spec.get('disable_set_ao') and recipe['head'] not in ('set', 'set_m2f'):
                    raise ValueError('Attention ablation requires a SET checkpoint')
                for key, expected in dict(DINO_PROCESSING, features=feature_description(recipe)).items():
                    if origin['model'].get(key) != expected:
                        raise ValueError(f'Unverified training preprocessing: {key}')
                rows, vocabulary = origin['categories'], []
                # Without this the scorer infers the full ontology from current_manifest.
                checked['config']['expected_categories'] = [
                    dict(id=row['id'], name=row['name']) for row in rows]
                rule = 'independent sigmoid >= confidence'
                spatial = dict(protocol=origin['spatial_protocol'], crop_size=origin['crop_size'],
                               crop_stride=origin['crop_stride'])
            else:
                if kind == 'sam3' and not check['bpe_checked']:
                    raise ValueError('Missing local SAM3 bpe_path')
                rows = config['vocabularies']['domain']
                vocabulary = adapters._vocabulary(rows)
                rule = ('softmax argmax and score >= confidence' if kind.startswith('stock_')
                        else 'independent score > 0 and score >= confidence')
                spatial = dict(protocol='whole native image, no external crop or stitching')
                if kind in adapters.CLIP_MODES and spec.get('tiling'):
                    spatial = dict(protocol='native RGB tiles, mean raw scores on overlaps', **spec['tiling'])
                if kind in adapters.FITTED_CLIP:
                    rule = 'independent sigmoid >= confidence'
                    training = read_json(check['preflight']['files']['config.json']['path'])
                    if (training.get('categories') != categories
                            or training.get('category_to_channel') != dataset['category_to_channel']
                            or training['maskclip']['vocabulary'] != vocabulary
                            or not training.get('coco_background')):
                        raise ValueError('FT training ontology, prompts or COCO policy differ from this comparison')
                    check['training_smoke'] = bool(training.get('smoke'))
                    scorer = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
                    audit = scorer._training_origin(training, dataset['paths']['manifest'])
                    if not audit['training_manifest_verified'] or audit['known_checkpoint_train_holdout_overlap']:
                        raise ValueError('MaskCLIP training manifest unavailable or TRAIN overlaps VAL/TEST')
                    check['training_origin'] = audit
                if kind == GLA:
                    rule = adapters.gla_clip.RULE
                    spatial = dict(protocol='GLA-CLIP forward_kv_expansion',
                                   **adapters.gla_clip.PROCESS)
            check.update(head=_project_head(rows, categories), vocabulary=vocabulary,
                         variant=variant, decision_rule=rule, spatial_protocol=spatial)
            if kind == GLA:
                for channel in check['head']:
                    channel['queries'] = [
                        dict(index=i, text=check['prompt_texts'][i])
                        for i, c in enumerate(check['query_channels']) if c == channel['channel']]
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as error:
            check.update(status='unavailable', reason=f'{type(error).__name__}: {error}')
    return checks


def refinement_policy(cap, source='lposs'):
    policy = dict(max_per_class=cap, coordinates='native half-open xyxy', text_used=False,
                  mask_encoding='numpy.packbits per accepted ROI mask, C order, big bit order',
                  combination='classwise max inside positive boxes, zero elsewhere')
    if source == 'yoloe':
        return dict(policy, source=source, order='vocabulary, -score, xyxy, prompt, detection',
                    rounding='floor left/top, ceil right/bottom', predict=adapters.yoloe.PREDICT)
    return dict(policy, connectivity=4, order='vocabulary, -area, y0, x0, y1, x1')


def _detect_yoloe(pool, cache, check, rgb, code, bank=None, restored=None):
    """One target pass per condition. No target annotations cross to YOLOE."""
    started = time.monotonic()
    detector, policy = check['detector'], check['policy']
    checked, vocabulary = detector['preflight'], check['vocabulary']
    bound = adapters.asset_fingerprint(checked)
    options = dict(checked['config'], s1_assets_sha256=bound)
    condition = check.get('visual')
    if bank:
        options['s1_measure'] = True
    channels = condition['active_channels'] if condition else None
    support = {}
    cost = None
    try:
        if restored:
            arrays, meta = visual.restored_arrays(cache, restored['detector_key'])
            for name in ('box_union', 'all_detection_union'):
                arrays.pop(name)
            if condition:
                support = {k: arrays.pop(k) for k in ('support_vectors', 'class_embeddings')}
        elif condition:
            options['s1_visual'] = True
            support, cost = bank.encode(pool, options, vocabulary, condition)
            arrays, meta = pool.detect_visual(options, vocabulary, rgb.copy(),
                                              support['class_embeddings'], channels)
        else:
            arrays, meta = pool.detect_boxes(options, vocabulary, rgb.copy())
    finally:
        pool.release()
    info = meta['method_metadata']
    if condition and info['embeddings_sha256'] != hash_array(support['class_embeddings']):
        raise ValueError('Changed visual embeddings')
    if adapters.asset_fingerprint(info['provenance']) != bound:
        raise ValueError('YOLOE model or source differs from preflight')
    data = adapters.yoloe.validate(arrays, info, rgb, vocabulary, channels)
    raw, boxes, classes, unions = adapters.yoloe.select(
        data, rgb.shape[:2], check['head'], vocabulary, detector['confidence'],
        policy['max_per_class'], channels)
    spec = dict(stage='yoloe_detection', schema='S1-004', code=code, model=checked,
                rgb=info['rgb_sha256'], vocabulary=vocabulary, head=check['head'],
                policy=policy, confidence=detector['confidence'])
    if condition:
        spec.update(schema=visual.SCHEMA, visual=condition,
                    support_sha256={k: hash_array(v) for k, v in support.items()})
    saved = cache.put(spec, dict(arrays, **unions, **support), meta)
    if restored and saved['cache_key'] != restored['detector_key']:
        raise ValueError('Detector changed during re-evaluation')
    batch = dict(rgb_sha256=info['rgb_sha256'], yoloe_sha256=saved['artifact_sha256'],
                 yoloe_cache_key=saved['cache_key'], vocabulary_sha256=digest(vocabulary),
                 confidence=check['confidence'], boxes=boxes)
    evidence = dict(policy=policy, proposals_sha256=digest(batch), classes=classes, **batch)
    if condition:
        evidence.update(visual=condition, support_sha256=spec['support_sha256'])
    record = dict(evidence, raw_detections=raw, transform=info['transform'],
                  detector_confidence=detector['confidence'], vocabulary=vocabulary,
                  detector_init_seconds=meta['init_seconds'],
                  detector_elapsed_seconds=meta['elapsed_seconds'],
                  detector_request_seconds=meta['request_elapsed_seconds'],
                  proposal_seconds=time.monotonic() - started)
    if bank:
        record['detector_peak_memory_bytes'] = info.get('peak_memory_bytes')
        record['support_encoding'] = cost if condition else None
    return batch, evidence, record, saved


def _verify_yoloe_parent(cache, parent, batch, check, rgb_sha256, proposals_sha256):
    """Bind the pending SAM3 request to the original detector commit."""
    spec = parent['spec']
    if (spec.get('visual') != check.get('visual')
            or spec['rgb'] != rgb_sha256 or batch['rgb_sha256'] != rgb_sha256
            or spec['vocabulary'] != check['vocabulary']
            or batch['vocabulary_sha256'] != digest(check['vocabulary'])):
        raise ValueError('YOLOE parent or batch differs from the RGB or ordered vocabulary')
    if (batch['yoloe_cache_key'] != parent['cache_key']
            or batch['yoloe_sha256'] != parent['artifact_sha256']
            or digest(batch) != proposals_sha256):
        raise ValueError('YOLOE batch differs from the original parent or proposal digest')
    verified = cache.inspect(spec)
    if verified is None:
        raise ValueError('YOLOE parent cache entry is missing or corrupt')
    if (verified['cache_key'] != parent['cache_key']
            or verified['artifact_sha256'] != parent['artifact_sha256']):
        raise ValueError('YOLOE parent cache key or artifact SHA-256 changed')
    if digest(verified) != digest(parent):
        raise ValueError('YOLOE parent marker changed before refinement')


def _proposal_batch(cache, parent, check, policy, rgb_sha256):
    """Read only this invocation's verified native LPOSS prediction and coverage."""
    import cv2

    spec = parent['spec']
    if (spec['rgb'] != rgb_sha256 or spec['model']['config']['kind'] != 'stock_lposs'
            or spec['vocabulary'] != check['vocabulary']):
        raise ValueError('LPOSS result does not match RGB, model or vocabulary')
    saved = cache.get(spec, names=['predictions', 'covered'])
    if not saved or saved[1]['artifact_sha256'] != parent['artifact_sha256']:
        raise ValueError('LPOSS parent artifact changed')
    arrays, record = saved
    boxes, classes = [], []
    for row, mask in zip(check['head'], arrays['predictions']):
        covered = (mask & arrays['covered']).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            covered, connectivity=policy['connectivity'])
        # Skip background. Sort the component table before limiting allocation of prompts.
        x, y, w, h, area = stats[1:].T
        order = np.lexsort((w, h, x, y, -area))
        selected = order[:policy['max_per_class']]
        classes.append(dict(class_id=row['category_id'], name=row['name'],
                            candidates=len(order), selected=len(selected),
                            discarded=dict(proposal_cap=len(order) - len(selected))))
        for i in selected:
            coords = [int(x[i]), int(y[i]), int(x[i] + w[i]), int(y[i] + h[i])]
            boxes.append(dict(channel=row['channel'], name=row['name'], xyxy=coords))
    batch = dict(rgb_sha256=rgb_sha256, lposs_sha256=record['artifact_sha256'],
                 confidence=check['confidence'], boxes=boxes)
    evidence = dict(policy=policy, lposs_cache_key=record['cache_key'],
                    proposals_sha256=digest(batch), classes=classes, **batch)
    return batch, evidence


def _box_coverage(batch, native, shape):
    """Require one accounted-for response per prompt, including empty responses."""
    metadata = native['metadata']
    boxes, extras = batch['boxes'], native['extra_arrays']
    counts, masks = extras.get('prompt_counts'), extras.get('accepted_masks')
    if (metadata.get('proposals_sha256') != digest(batch)
            or metadata.get('text_used') is not False or metadata.get('prompt_texts') != []
            or metadata.get('positive_boxes') is not True):
        raise ValueError('SAM3 response does not match the geometric prompts')
    if (set(extras) != {'prompt_counts', 'accepted_masks'} or counts.dtype != np.int32
            or counts.shape != (len(boxes), 2) or np.any(counts < 0)
            or np.any(counts[:, 1] > counts[:, 0]) or masks.dtype != np.uint8 or masks.ndim != 1):
        raise ValueError('Expected per-box SAM3 counts and accepted masks')
    coverage = np.zeros_like(native['scores'], dtype=bool)
    height, width = shape
    prompts = metadata['normalized_cxcywh']
    if len(prompts) != len(boxes):
        raise ValueError('Unexpected number of SAM3 prompts')
    for box, prompt in zip(boxes, prompts):
        x0, y0, x1, y1 = box['xyxy']
        cx, cy, w, h = prompt
        restored = [(cx - w / 2) * width, (cy - h / 2) * height,
                    (cx + w / 2) * width, (cy + h / 2) * height]
        if not np.allclose(restored, box['xyxy'], rtol=0, atol=1e-6):
            raise ValueError('SAM3 prompt does not round-trip to its native box')
        coverage[box['channel'], y0:y1, x0:x1] = True
    if np.any(native['scores'], where=~coverage):
        raise ValueError('SAM3 scores outside the requested class boxes')
    return coverage


def _dino_audit(check, dataset):
    """Derive checkpoint identity evidence from the files bound during preflight."""
    files = check['preflight']['files']
    training = files['config.json']
    config = read_json(training['path'])
    if sha256(training['path']) != training['sha256']:
        raise ValueError('DINO training config changed since preflight')
    scorer = importlib.import_module('facade_change.methods.2026-10-14_semantic_dino')
    audit = scorer._training_origin(config, dataset['paths']['manifest'])
    if audit['current_manifest'] != files['current_manifest']:
        raise ValueError('DINO audit manifest changed since preflight')
    return audit


def _native_prediction(pool, check, rgb, run, *, batch=None, keep_worker=False, support=None):
    """Only the corresponding opt-in operations can receive boxes or TRAIN masks."""
    checked = check['preflight']
    bound = adapters.asset_fingerprint(checked)
    options = dict(checked['config'], s1_assets_sha256=bound)
    if check['kind'] == 'sam3' and 'yoloe_visual_support' in run['config']['selection']:
        options['s1_measure'] = True
    try:
        if check['kind'] == 'rns':
            options.update(s1_measure=True, support=rns.bindings(check))
            native = pool.predict_rns(options, check['vocabulary'], rgb, support)
        elif batch is None:
            native = pool.predict(options, check['vocabulary'], rgb.copy())
        else:
            native = pool.refine_boxes(options, check['vocabulary'], rgb.copy(), batch)
        run['inference_performed'] = True
    finally:
        if not keep_worker:
            pool.release()

    shape = rgb.shape[:2]
    worker.validate_prediction(native, shape)
    metadata = native['metadata']
    if adapters.asset_fingerprint(metadata['provenance']) != bound:
        raise ValueError('Worker model/source provenance differs from preflight')
    if native['score_kind'] != check['score_kind']:
        raise ValueError('Unexpected native score_kind')
    names = [c['name'] for c in check['head']]
    if native['class_names'] != names or metadata.get('class_names', names) != names:
        raise ValueError('Native class order differs from the declared head or vocabulary')
    class_coverage = None
    if check['kind'] == DINO:
        audit = metadata.get('checkpoint_origin_audit', {})
        if audit.get('current_manifest') != checked['files']['current_manifest']:
            raise ValueError('DINO audit current_manifest differs from the selected dataset')
        if 'batch_id' in run:
            expected = _dino_audit(check, run['dataset_provenance'])
            if digest(audit) != digest(expected):
                raise ValueError('DINO worker audit conflicts with the bound training origin '
                                 'and selected manifest')
        origin = check['origin']
        checkpoint = metadata.get('head_checkpoint')
        actual = checkpoint.get('sha256') if isinstance(checkpoint, dict) else None
        expected = checked['files']['best.pth']['sha256']
        if actual != expected:
            raise ValueError('DINO worker best.pth SHA-256 differs from preflight: '
                             f'expected {expected}, got {actual}')
        if metadata.get('disable_set_ao', False) != checked['config'].get('disable_set_ao', False):
            raise ValueError('DINO worker used a different attention optimization setting')
        declared = origin['model']
        recipe = saved_recipe(declared)
        loaded = metadata.get('backbone_provenance')
        if (metadata.get('architecture') != recipe or not isinstance(loaded, dict)
                or loaded.get('architecture') != recipe
                or loaded.get('head', declared['head']) != declared['head']
                or loaded.get('lora_block_indices', []) != declared.get('lora_block_indices', [])):
            raise ValueError('DINO worker architecture differs from training declaration')
        for field in ('categories', 'category_to_channel', 'crop_size', 'crop_stride'):
            if metadata[field] != origin[field]:
                raise ValueError(f'Worker {field} differs from training declaration')
        # The shared scorer also describes a temporal delta that was never run.
        pair_fields = {'semantic_delta', 'uncertainty', 'uncertainty_gating', 'support_policy',
                       'export_probabilities', 'output_kind'}
        metadata = {k: v for k, v in metadata.items() if k not in pair_fields}
        metadata.update(method=DINO, score=native['score_kind'])
    elif check['kind'] == GLA:
        adapters.gla_clip.verify(native, rgb, check['vocabulary'])
    elif batch is not None:
        class_coverage = _box_coverage(batch, native, shape)
    elif 'prompt_texts' in metadata:
        texts = [text for row in check['vocabulary'] for text in row['prompts']]
        if metadata['prompt_texts'] != texts:
            raise ValueError('Worker prompts differ from the frozen vocabulary')
    extras = native.get('extra_arrays', {})
    covered = native.get('covered', extras.get('covered'))
    if class_coverage is not None:
        covered = class_coverage.any(axis=0)
    if covered is None:
        covered = np.ones(shape, bool)
    if not isinstance(covered, np.ndarray) or covered.dtype != bool or covered.shape != shape:
        raise ValueError('Expected boolean prediction coverage on the native RGB grid')
    scores, predicted, _ = semantic_prediction(native, check['vocabulary'], check['variant'],
                                               check['confidence'])
    predicted[:, ~covered] = False
    if check['kind'] == 'sam3':
        predicted &= scores > 0
    arrays = dict(scores=scores, predictions=predicted, covered=covered)
    if class_coverage is not None:
        arrays['class_covered'] = class_coverage
    arrays.update({worker.EXTRA_PREFIX + key: value for key, value in extras.items()})
    return arrays, dict(method_metadata=metadata, class_names=names,
                        init_seconds=metadata.get('init_seconds'),
                        elapsed_seconds=native['elapsed_seconds'],
                        request_elapsed_seconds=native.get('request_elapsed_seconds'),
                        peak_memory_bytes=metadata.get('peak_memory_bytes'))


def _native_spec(check, run):
    # Native exports do not depend on GT or on which other models are available.
    return dict(stage='segmentation_native', schema='S1-002', code=run['source_sha256'],
                rgb=run['rgb_sha256'], model=check['preflight'],
                vocabulary=check['vocabulary'], score_kind=check['score_kind'],
                decision_rule=check['decision_rule'], confidence=check['confidence'])


def _save_native(check, arrays, metadata, cache, run, refinement=None):
    spec = _native_spec(check, run)
    if check['kind'] == 'rns':
        details = metadata['method_metadata']
        spec.update(schema='S1-010', code_rns=check['code'], head=check['head'],
                    processing=check['spatial_protocol'], support=check['candidates'],
                    selected=details['selected'], geometry=details['geometry'],
                    proposals=details['proposals'])
    if check['kind'] == GLA:
        verified = metadata['method_metadata']
        spec.update(schema='S1-005', head=check['head'], processing=check['spatial_protocol'],
                    geometry=verified['geometry'],
                    model_input_sha256=verified['model_input_sha256'])
    if refinement is not None:
        spec.update(schema='S1-004' if 'yoloe_sha256' in refinement else 'S1-003',
                    refinement=refinement)
        if 'visual' in refinement:
            spec['schema'] = visual.SCHEMA
    return cache.put(spec, arrays, metadata)


def _prompt_results(evidence, arrays, meta):
    """Keep empty and rejected prompts distinct, alongside the original proposal list."""
    classes = [dict(c, accepted_masks=0, rejected_prompts=0) for c in evidence['classes']]
    prompts = []
    normalized = meta['method_metadata']['normalized_cxcywh']
    counts = arrays['extra__prompt_counts']
    masks = arrays['extra__accepted_masks']
    union = np.zeros_like(arrays['predictions'])
    offset = 0
    for box, coords, (instances, accepted) in zip(evidence['boxes'], normalized, counts):
        entry = classes[box['channel']]
        reason = None
        start = offset
        if accepted:
            x0, y0, x1, y1 = box['xyxy']
            pixels = (x1 - x0) * (y1 - y0)
            stride = (pixels + 7) // 8
            offset += int(accepted) * stride
            packed = masks[start:offset].reshape(int(accepted), stride)
            padding = (1 << (stride * 8 - pixels)) - 1
            if np.any(packed[:, -1] & padding) or not packed.any(axis=1).all():
                raise ValueError('Invalid padding or empty accepted SAM3 mask')
            merged = np.unpackbits(np.bitwise_or.reduce(packed), count=pixels)
            union[box['channel'], y0:y1, x0:x1] |= merged.reshape(y1 - y0, x1 - x0).astype(bool)
        else:
            reason = 'no_instances' if not instances else 'no_positive_mask_in_box'
            entry['rejected_prompts'] += 1
        entry['accepted_masks'] += int(accepted)
        prompts.append(dict(box, class_id=entry['class_id'], normalized_cxcywh=coords,
                            instances=int(instances), accepted_masks=int(accepted),
                            mask_bytes=[start, offset], rejection=reason))
    if offset != masks.size or not np.array_equal(union, arrays['predictions']):
        raise ValueError('SAM3 accepted masks disagree with predictions')
    return dict(evidence, classes=classes, boxes=prompts, status='completed')


def _class_coverage(rows, names, arrays, frame):
    """Diagnostics only, after prediction. Coverage never restricts the metric support."""
    for row in rows:
        if row['status'] != 'evaluated':
            continue
        channel = names.index(row['class_name'])
        covered = arrays['covered']
        if 'class_covered' in arrays:
            covered = arrays['class_covered'][channel]
            target = (frame['packed'] & (1 << row['channel'])) != 0
            missed = frame['valid'] & target & ~arrays['predictions'][channel]
            row.update(fn_outside_boxes=int((missed & ~covered).sum()),
                       fn_inside_boxes=int((missed & covered).sum()))
        count = int((covered & frame['valid']).sum())
        row.update(covered_pixels=int(covered.sum()), covered_known_pixels=count,
                   coverage_fraction=count / row['valid_pixels'])


def _box_control(arrays, names, frame, run, rows, active=slice(None)):
    """Localization control on the full reference support, only after prompting."""
    control = report.segmentation_metrics(
        None, arrays['class_covered'][active], names, frame['packed'], frame['valid'],
        run['categories'], run['category_to_channel'])
    for row, box in zip(rows, control):
        positives = box['positive_pixels']
        row.update(gt_positive_pixels_reached=box['tp'],
                   pixel_reach=box['tp'] / positives if positives else None)
    return control


def _paired_differences(metrics, method=REFINED):
    refined = {r['class_id']: r for r in metrics
               if r['segmenter'] == method and r['status'] == 'evaluated'}
    pairs = []
    for row in metrics:
        other = refined.get(row['class_id'])
        if (not other or row['segmenter'] in (method, *YOLOE_METHODS)
                or row['status'] != 'evaluated'):
            continue
        pair = dict(baseline=row['segmenter'], baseline_unit_id=row['unit_id'],
                    refined_unit_id=other['unit_id'], class_id=row['class_id'],
                    class_name=row['class_name'], valid_pixels=row['valid_pixels'])
        for field in ('tp', 'fp', 'fn', 'f1', 'iou', 'coverage_fraction'):
            pair['delta_' + field] = (None if None in (other[field], row[field])
                                      else other[field] - row[field])
        pairs.append(pair)
    return pairs


def _frame_checks(config, categories, dataset, variants, vocabulary_key, *, methods=None):
    policy = config['selection'].get('refine_lposs')
    yoloe_policy = config['selection'].get('refine_yoloe')
    checks = _compare_preflight(config, categories, dataset, variants, vocabulary_key, methods=methods)
    if policy or yoloe_policy:
        sam = dict(checks['sam3'], spatial_protocol=dict(protocol='whole RGB, positive boxes'),
                   decision_rule='max in class boxes, score > 0 and >= confidence')
    if policy:
        checks[REFINED] = dict(sam, plan='S1.11', policy=policy)
        stock = checks['lposs_stock']
        if stock['status'] != 'resources_checked':
            checks[REFINED].update(status='unavailable', reason='LPOSS: ' + stock['reason'])
    if yoloe_policy:
        detector = _yoloe_check(config)
        checks[YOLOE_REFINED] = dict(sam, plan='S1.9', policy=yoloe_policy, detector=detector)
        if detector['status'] != 'resources_checked':
            checks[YOLOE_REFINED].update(status='unavailable', reason=detector['reason'])
    return checks


def compare_frame(out, cache, run, event, variants, vocabulary_key, *, data=None, checks=None,
                  bank=None, support=None, pool=None):
    config = run['config']
    frame = _selected_frame(config['selection'], cache, run, data)
    if checks is None:
        checks = _frame_checks(config, run['categories'], run['dataset_provenance'],
                               variants, vocabulary_key)
    if REFINED in checks or YOLOE_REFINED in checks:
        if config['selection'].get('coco_background'):
            run['grid'].update(background_pixels=int(((frame['packed'] == 0) & frame['valid']).sum()),
                               unknown_label_pixels=int((~frame['valid']).sum()))
        else:
            run['grid'].update(unknown_label_pixels=int((frame['packed'] == 0).sum()),
                               invalid_known_pixels=int(((frame['packed'] != 0)
                                                         & ~frame['support']).sum()))
    if pool is not None:
        if len(checks) != 1:
            raise ValueError('A persistent worker requires exactly one independent method')
        return _compare_methods(out, cache, run, event, pool, frame, checks, bank, support, keep=True)
    with remote.SemanticPool(log_dir=out / 'logs') as pool:
        return _compare_methods(out, cache, run, event, pool, frame, checks, bank, support)


def _detector_name(name):
    return 'yoloe' if name == YOLOE_REFINED else name.removesuffix('_sam3')


def _compare_methods(out, cache, run, event, pool, frame, checks, bank=None, support=None, *, keep=False):
    policy = checks.get(REFINED, {}).get('policy')
    yoloe = checks.get(YOLOE_REFINED)
    blocked = {name: c['reason'] for name, c in checks.items()
               if c['status'] != 'resources_checked'}
    atomic_json(out / 'preflight.json', dict(segmenters=checks, blocked=blocked))
    event('preflight', blocked=blocked)
    if sha256(run['input_config']['path']) != run['input_config']['sha256']:
        raise ValueError('Input config changed during preflight')

    # Keep the detector outside the SAM3 worker lifetime, including with both flags.
    detections, detector_errors = {}, {}
    restored = run.get('native_reuse', {})
    for name in YOLOE_METHODS:
        if name not in checks or name in blocked:
            continue
        detector_name = _detector_name(name)
        event('method_started', segmenter=detector_name)
        try:
            detection = _detect_yoloe(pool, cache, checks[name], frame['rgb'],
                                      run['source_sha256'], bank, restored.get(name))
            _, _, record, detector_parent = detection
            run['inference_performed'] |= not restored
            _bind_cache_evidence(run, detector_parent, name)
            _publish_evidence(run, out / f'{detector_name}_detections.json', record, name)
            detections[name] = detection
            event('method_completed', segmenter=detector_name, cache_key=record['yoloe_cache_key'])
        except Exception as error:
            detector_errors[name] = f'{type(error).__name__}: {error}'
            event('method_failed', segmenter=detector_name, reason=detector_errors[name])

    known = frame['valid']
    parent = None
    coverage, metrics, supported = [], [], []
    box_controls = {}
    run.update(units=[], comparison_complete=False)
    for name, check in checks.items():
        context = dict(run_id=run['run_id'], plan=check['plan'], segmenter=name,
                       image_id=run['image']['image_id'], split=run['image']['split'])
        result = dict(context, status='blocked', reason=blocked.get(name))
        coverage.append(result)
        if name in blocked:
            if check['status'] == 'failed':
                result.update(status='failed')
            continue
        if name in detector_errors:
            result.update(status='failed', reason=detector_errors[name])
            continue
        if name == REFINED and parent is None:
            result.update(reason='No verified native stock LPOSS result')
            continue
        event('method_started', segmenter=name)
        started = time.monotonic()
        batch, evidence = None, None
        prefix = _detector_name(name) + '_' if name in detections else ''
        prompt_path = out / (prefix + 'proposals.json')
        try:
            if name == REFINED:
                batch, evidence = _proposal_batch(cache, parent, check, policy, run['rgb_sha256'])
                result.update(proposal_seconds=time.monotonic() - started,
                              lposs_elapsed_seconds=parent['elapsed_seconds'],
                              lposs_sha256=parent['artifact_sha256'])
            elif name in detections:
                batch, evidence, record, detector_parent = detections[name]
                if bank:
                    result.update(support_encoding=record['support_encoding'],
                                  detector_peak_memory_bytes=record['detector_peak_memory_bytes'])
                if 'visual' in check:
                    result['active_class_ids'] = check['visual']['active_class_ids']
                result.update({k: record[k] for k in (
                    'proposal_seconds', 'detector_elapsed_seconds', 'detector_init_seconds',
                    'detector_request_seconds', 'yoloe_sha256', 'yoloe_cache_key')})
            if batch is not None:
                result.update(proposals_sha256=evidence['proposals_sha256'],
                              selected_proposals=len(batch['boxes']))
            reuse = ((name == 'sam3' and policy is not None and parent is not None)
                     or (name in ('sam3', REFINED, *YOLOE_METHODS) and bool(detections)
                         and name != next(reversed(detections))))
            if name in detections:
                _verify_yoloe_parent(cache, detector_parent, batch, check, run['rgb_sha256'],
                                     record['proposals_sha256'])
            if restored:
                arrays, meta = visual.restored_arrays(cache, restored[name]['cache_key'])
                result['native_reused'] = True
            else:
                arrays, meta = _native_prediction(pool, check, frame['rgb'], run,
                                                  batch=batch, keep_worker=keep or reuse, support=support)
            if check['kind'] == 'rns':
                result['rns'] = rns.evidence(check, arrays, meta, run['rgb_sha256'])
            if evidence is not None:
                prompts = _prompt_results(evidence, arrays, meta)
                _publish_evidence(run, prompt_path, prompts, name)
                classes = prompts['classes']
                result.update(accepted_masks=sum(c['accepted_masks'] for c in classes),
                              rejected_prompts=sum(c['rejected_prompts'] for c in classes))
        except Exception as error:
            unsupported = (batch is not None or check['kind'] == 'rns') and isinstance(
                error, NotImplementedError)
            result.update(status='blocked' if unsupported else 'failed',
                          reason=f'{type(error).__name__}: {error}',
                          wall_seconds=time.monotonic() - started)
            if evidence is not None:
                failed = dict(evidence, status=result['status'], reason=result['reason'])
                _publish_evidence(run, prompt_path, failed, name)
            event('method_' + result['status'], segmenter=name, reason=result['reason'])
            continue
        if hash_array(frame['rgb']) != run['rgb_sha256']:
            raise ValueError('Source RGB changed during inference')
        native = _save_native(check, arrays, meta, cache, run, evidence)
        if restored and native['cache_key'] != restored[name]['cache_key']:
            raise ValueError('Native identity changed during re-evaluation')
        _bind_cache_evidence(run, native, name)
        if policy and name == 'lposs_stock':
            parent = native
        active = check.get('visual', {}).get('active_channels', slice(None))
        names = meta['class_names']
        scored = [names[i] for i in active] if 'visual' in check else names
        rows = report.segmentation_metrics(
            arrays['scores'][active], arrays['predictions'][active], scored,
            frame['packed'], known, run['categories'], run['category_to_channel'],
            coco_background=run['config']['selection'].get('coco_background', False))
        if policy or yoloe or name == GLA or 'queue_methods' in run:
            _class_coverage(rows, meta['class_names'], arrays, frame)
        if yoloe and batch is not None:
            box_controls[name] = _box_control(arrays, scored, frame, run, rows, active)
            if bank and name in detections:
                visual.instance_metrics(bank.data, run['image']['image_id'], frame, rows,
                                        prompts, arrays['extra__accepted_masks'])
        if name not in visual.MODES:
            supported.append({r['class_id'] for r in rows if r['status'] == 'evaluated'})
        covered = arrays['covered']
        if name == GLA:
            result.update(tie_pixels=meta['method_metadata']['tie_pixels'], exclusive=True)
        if 'batch_id' in run:
            if check['kind'] == DINO:
                run['checkpoint_origin_audit'] = meta['method_metadata']['checkpoint_origin_audit']
                if name != DINO:
                    run['dino_method'] = name
            if name in adapters.FITTED_CLIP:
                run.setdefault('clip_audits', {})[name] = dict(origin=check['training_origin'],
                                                                smoke=check['training_smoke'])
                if not name.endswith('_depth1'):
                    run['maskclip_origin_audit'] = check['training_origin']
                    run['maskclip_training_smoke'] = check['training_smoke']
            result['diagnostic_only'] = _diagnostic_only(run, name)
            run['diagnostic_only'] |= result['diagnostic_only']
        result.update(status='completed', covered_pixels=int(covered.sum()),
                      uncovered_pixels=int((~covered).sum()), known_pixels=int(known.sum()),
                      uncovered_known_pixels=int((known & ~covered).sum()),
                      init_seconds=meta['init_seconds'], elapsed_seconds=meta['elapsed_seconds'],
                      request_elapsed_seconds=meta['request_elapsed_seconds'],
                      peak_memory_bytes=meta['peak_memory_bytes'],
                      wall_seconds=time.monotonic() - started)
        key = native['cache_key']
        unit_id = digest([run['input_cache_key'], key, native['artifact_sha256']])
        unit = dict(result, unit_id=unit_id, cache_key=key,
                    cache_artifact=str(cache.root / native['artifact_path']),
                    artifact_sha256=native['artifact_sha256'],
                    input_cache_key=run['input_cache_key'],
                    rgb_sha256=run['rgb_sha256'], head=check['head'], variant=check['variant'],
                    vocabulary=check['vocabulary'], score_kind=check['score_kind'],
                    decision_rule=check['decision_rule'], confidence=check['confidence'],
                    spatial_protocol=check['spatial_protocol'], metrics=rows)
        if name == GLA:
            unit['spatial_protocol'] = dict(check['spatial_protocol'],
                                            geometry=meta['method_metadata']['geometry'])
        # Bind the evaluation in memory, separately from the label-independent native key.
        if 'batch_id' in run:
            run['unit_bindings'][unit_id] = dict(segmenter=name, cache_key=key,
                                                 detector_key=unit.get('yoloe_cache_key'),
                                                 unit_digest=digest(unit))
        atomic_json(out / 'units' / (unit_id + '.json'), unit)
        run['units'].append(unit_id)
        run['records'] += 1
        metrics.extend(dict(context, unit_id=unit_id, **row) for row in rows)
        event('method_completed', segmenter=name, unit_id=unit_id, cache_key=key)
        del arrays

    common = sorted(set.intersection(*supported)) if len(supported) >= 2 else []
    for row in metrics:
        row['comparable'] = row['class_id'] in common and row['status'] == 'evaluated'
    run['comparison_complete'] = bool(common) and run['records'] == len(checks)
    report._write_csv(out / 'coverage.csv', coverage)
    report._write_csv(out / 'per_unit.csv', metrics)
    summary = dict(comparison_complete=run['comparison_complete'], common_class_ids=common,
                   methods=coverage, classes=metrics)
    if policy or yoloe:
        summary.update(grid=run['grid'], paired_differences=_paired_differences(metrics))
    if yoloe:
        summary.update(box_union_localization_controls=box_controls,
                       yoloe_paired_differences=_paired_differences(metrics, YOLOE_REFINED))
    atomic_json(out / 'metrics.json', summary)
    if run['comparison_complete'] or (keep and run['records'] == 1 and supported and supported[0]):
        return 'completed', 0
    run['reason'] = {r['segmenter']: r['reason'] for r in coverage if r['reason']} or (
        'No common evaluable classes')
    return 'incomplete', 1 if any(r['status'] == 'failed' for r in coverage) else 2


def _building(image):
    value = image.get('building_id')
    if image.get('metadata_status') == 'reviewed' and value is not None:
        return str(value).strip().casefold() or None
    return None


def _diagnostic_only(run, method):
    if run['image']['split'] == 'train' or _building(run['image']) is None:
        return True
    if method in adapters.FITTED_CLIP:
        details = run.get('clip_audits', {}).get(method, {})
        audit = details.get('origin', run.get('maskclip_origin_audit', {}))
        return (details.get('smoke', run.get('maskclip_training_smoke', False))
                or not audit.get('checkpoint_train_holdout_identity_disjointness_verified', False))
    audit = run.get('checkpoint_origin_audit', {})
    return method == run.get('dino_method', DINO) and not audit.get(
        'checkpoint_train_holdout_identity_disjointness_verified', False)


def _reason(row):
    if row.get('status') in ('unsupported_class', 'no_evaluable_pixels'):
        return row['status']
    if row['f1'] is None:
        return 'no positives in either prediction or reference'
    return None


def _undefined_metrics(row):
    reasons = {}
    for name in (*report.METRICS, 'coverage_fraction', 'pixel_reach'):
        if name in row and row[name] is None:
            if row.get('status', 'evaluated') != 'evaluated':
                reasons[name] = row['status']
            elif name in ('recall', 'pixel_reach'):
                reasons[name] = 'no reference positives'
            elif name == 'fpr':
                reasons[name] = 'no reference negatives'
            else:
                reasons[name] = 'zero denominator'
    return reasons


def _pool_class(rows, category):
    """One native count vector per matched frame, no fictitious building IDs."""
    if not rows:
        return {}
    diagnostic = {r['building_id'] for r in rows if r['diagnostic_only']}
    records = [dict(image_id=r['image_id'], building_id=r['building_id'],
                    counts=[[r['tp'], r['fp'], r['fn']]]) for r in rows]
    pooled = aggregate_metrics(records, [category])
    return {b['building_id']: dict(b['classes'][0], frame_count=b['image_count'],
                                   diagnostic_only=b['building_id'] in diagnostic)
            for b in pooled['per_building']}


def _class_results(header, rows):
    category = dict(id=header['class_id'], name=header['class_name'])
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['building_id']].append(row)
    buildings = []
    for key, result in _pool_class(rows, category).items():
        members = grouped[key]
        counts = {field: sum(r[field] for r in members)
                  for field in ('valid_pixels', 'covered_known_pixels', 'tn')}
        current = dict(header, building_id=key, building_count=1, **counts)
        for field in ('tp', 'fp', 'fn', 'f1', 'iou', 'frame_count', 'diagnostic_only'):
            current[field] = result[field]
        current.update(coverage_fraction=counts['covered_known_pixels'] / counts['valid_pixels'],
                       fpr=current['fp'] / (current['fp'] + current['tn'])
                       if current['fp'] + current['tn'] else None,
                       undefined_reason=_reason(current))
        if 'fn_inside_boxes' in members[0]:
            for field in ('fn_inside_boxes', 'fn_outside_boxes', 'gt_positive_pixels_reached'):
                current[field] = sum(r[field] for r in members)
            positives = current['tp'] + current['fn']
            current['pixel_reach'] = (current['gt_positive_pixels_reached'] / positives
                                      if positives else None)
        current['undefined_metrics'] = _undefined_metrics(current)
        buildings.append(current)
    defined = [b for b in buildings if b['f1'] is not None]
    summary = dict(header, frame_count=len(rows), building_count=len(buildings),
                   diagnostic_only=any(r['diagnostic_only'] for r in rows),
                   defined_buildings=len(defined),
                   defined_frames=sum(b['frame_count'] for b in defined),
                   f1=report._mean(b['f1'] for b in defined),
                   iou=report._mean(b['iou'] for b in defined),
                   coverage_fraction=report._mean(b['coverage_fraction'] for b in buildings),
                   undefined_reason=None if defined else (
                       'zero denominator' if rows else 'no evaluated frames with known building'))
    return buildings, summary


def _matched_results(header, first, second):
    """Intersect frame IDs before pooling. Undefined scores have no paired delta."""
    category = dict(id=header['class_id'], name=header['class_name'])
    common = first.keys() & second.keys()
    sides = [_pool_class([side[k] for k in common], category) for side in (first, second)]
    paired = []
    for key, left in sides[0].items():
        right = sides[1][key]
        row = dict(header, building_id=key, frame_count=left['frame_count'], building_count=1,
                   diagnostic_only=left['diagnostic_only'] or right['diagnostic_only'])
        for metric in ('f1', 'iou'):
            a, b = left[metric], right[metric]
            row['left_' + metric], row['right_' + metric] = a, b
            row['delta_' + metric] = None if a is None or b is None else b - a
        row['undefined_reason'] = 'undefined side' if row['delta_f1'] is None else None
        paired.append(row)
    defined = [b for b in paired if b['delta_f1'] is not None]
    summary = dict(header, frame_count=len(common), building_count=len(paired),
                   left_only=len(first) - len(common), right_only=len(second) - len(common),
                   diagnostic_only=any(b['diagnostic_only'] for b in paired),
                   defined_buildings=len(defined),
                   defined_frames=sum(b['frame_count'] for b in defined),
                   delta_f1=report._mean(b['delta_f1'] for b in defined),
                   delta_iou=report._mean(b['delta_iou'] for b in defined),
                   undefined_reason=None if defined else (
                       'undefined side' if common else 'no matching frame/class keys'))
    return paired, summary


def _batch_methods(run):
    if 'queue_methods' in run:
        return tuple(run['queue_methods'])
    selection = run['config']['selection']
    methods = tuple(name for _, name, _ in _comparison_methods(selection)) + (REFINED, YOLOE_REFINED)
    if 'yoloe_visual_support' in selection:
        methods += tuple(visual.MODES)
    if 'rns_support' in selection:
        methods += ('rns',)
    return methods


def _batch_metrics(rows, categories, methods=BATCH_METHODS):
    indexed = defaultdict(dict)
    for row in rows:
        if row['building_id'] is not None and row['status'] == 'evaluated':
            indexed[row['class_id'], row['segmenter']][row['image_id']] = row
    buildings, classes, matches, differences = [], [], [], []
    for category in categories:
        key = category['id']
        header = dict(class_id=key, class_name=category['name'])
        for name in methods:
            detail, summary = _class_results(dict(header, segmenter=name),
                                             list(indexed[key, name].values()))
            buildings.extend(detail)
            classes.append(summary)
        for left, right in combinations(methods, 2):
            detail, summary = _matched_results(dict(header, left=left, right=right),
                                               indexed[key, left], indexed[key, right])
            matches.extend(detail)
            differences.append(summary)
    return dict(aggregation='sum counts per building, equal mean of defined building scores',
                delta_sign='right_minus_left', per_building=buildings, per_class=classes,
                paired_by_building=matches, paired_differences=differences)


def _batch_selection(run):
    selection = run['config']['selection']
    split = selection['split']
    few_shot = 'yoloe_visual_support' in selection or 'rns_support' in selection
    splits = ('train', 'val') if few_shot else (split,)
    data = PreparedData(selection['dataset'], splits=splits,
                        coco_background=selection.get('coco_background', False))
    ids = [_selected_id(data, split, value) for value in selection['image_ids']]
    masks = {}
    for key in ids:
        filename = selection['valid_masks'].get(str(key))
        if filename is not None:
            path = Path(filename).expanduser().resolve()
            if few_shot:
                image = data.images[key]
                _, masks[key] = _validity_mask(path, (image['height'], image['width']))
            else:
                masks[key] = dict(path=str(path), sha256=sha256(path) if path.is_file() else None)
    if len({m['path'] for m in masks.values()}) != len(masks):
        raise ValueError('Each validity mask must belong to a single image ID')
    mapping = data.metadata['category_to_channel']
    categories = report._ontology(data.categories, mapping)
    run.update(dataset_provenance=data.metadata, categories=categories,
               category_to_channel=mapping, ontology_sha256=digest([categories, mapping]),
               images=[data.images[key] for key in ids])
    return data, masks


def _single_config(config, key):
    selection = dict(config['selection'])
    selection.pop('image_ids')
    selection.update(image_id=str(key), valid_mask=selection.pop('valid_masks').get(str(key)))
    return dict(config, selection=selection)


def _attempt_frame(folder, batch, config, data, checks, mask, variants, vocabulary_key,
                   bank=None, replay=None, support=None, *, pool=None):
    started = time.monotonic()
    out = new_directory(folder)
    run = dict(run_record('semantic_routes', config), run_id=out.name, batch_id=batch['run_id'],
               schema=batch['schema'], task='S1-005', mode='compare', seed=None,
               source_sha256=batch['source_sha256'], input_config=batch['input_config'],
               config_revision=digest(config), inference_performed=False, diagnostic_only=False,
               reason=None, records=0, unit_bindings={}, evidence_bindings={})
    if batch.get('kind') in ('segmentation_full', 'segmentation_estimate'):
        run['queue_methods'] = list(checks)
    if mask:
        run['validity_mask'] = mask

    def event(kind, **fields):
        _event(out, kind, run_id=run['run_id'], **fields)

    event('request_started', mode='compare')
    atomic_json(out / 'resolved_config.json', config)
    atomic_json(out / 'run.json', run)
    try:
        cache = Cache(out / 'cache', event=event)
        if replay:
            entry, saved = replay
            run['native_parent'] = dict(path=entry['run_path'], sha256=entry['run_sha256'])
            run['native_reuse'] = visual.restore(cache, Path(entry['run_path']).parent, saved)
            event('native_reused', parent=run['native_parent'])
        status, code = compare_frame(out, cache, run, event,
                                     variants, vocabulary_key, data=data, checks=checks,
                                     bank=bank, support=support, **({'pool': pool} if pool is not None else {}))
    except (Exception, KeyboardInterrupt) as error:
        run['reason'] = f'{type(error).__name__}: {error}'
        status, code = (('interrupted', 130) if isinstance(error, KeyboardInterrupt)
                        else ('failed', 1))
    event('request_' + status, reason=run['reason'])
    run.update(elapsed_seconds=time.monotonic() - started, exit_code=code)
    finish_record(out, run, status)
    return run


def _artifact_errors(folder, run):
    """Attribute damaged files using the original bindings, never the damaged JSON."""
    owners = {}
    for key, binding in run['unit_bindings'].items():
        owners[key] = owners[binding['cache_key']] = binding['segmenter']
        if binding['detector_key']:
            owners[binding['detector_key']] = binding['segmenter']
    inventory = run['artifact_sha256']
    bindings = run['evidence_bindings']
    # A deleted dependency may never have made it into the closing inventory.
    for relative in dict.fromkeys((*bindings, *inventory)):
        path = folder / relative
        binding = bindings.get(relative)
        owner = binding['owner'] if binding else owners.get(path.stem)
        try:
            if relative not in inventory:
                raise ValueError('Missing from frame inventory')
            if binding and (path.is_symlink() or not path.is_file()):
                raise ValueError('Missing or non-regular evidence file')
            actual = sha256(path)
            if actual != inventory[relative]:
                raise ValueError('Artifact SHA-256 mismatch')
            if binding:
                published = digest(read_json(path)) if path.suffix == '.json' else actual
                if published != binding['digest']:
                    raise ValueError('Published evidence SHA-256 mismatch')
        except (OSError, ValueError) as error:
            label = owner or ('shared input' if binding else 'shared frame')
            yield owner, f'{label}: {error}: {path}'


def _published_unit(folder, run, key):
    """Read the same verified evaluation on first aggregation and on resume."""
    binding = run['unit_bindings'][key]
    path = folder / 'units' / (key + '.json')
    unit = read_json(path)
    if (digest(unit) != binding['unit_digest'] or unit['unit_id'] != key
            or unit['segmenter'] != binding['segmenter']
            or unit['cache_key'] != binding['cache_key']):
        raise ValueError(f'Published unit digest mismatch: {path}')
    archive = f"cache/objects/{unit['cache_key']}.npz"
    if run['artifact_sha256'].get(archive) != unit['artifact_sha256']:
        raise ValueError(f'Native archive SHA-256 mismatch: {archive}')
    for row in unit['metrics']:
        if row['status'] != 'evaluated':
            continue
        if row['valid_pixels'] != run['grid']['known_pixels']:
            raise ValueError('Changed evaluation support')
        if (unit['segmenter'] in (REFINED, *YOLOE_METHODS)
                and row['fn_inside_boxes'] + row['fn_outside_boxes'] != row['fn']):
            raise ValueError('Box FN counts do not sum to total FN')
    return unit


def _frame_link(folder, image, committed):
    return dict(image_id=image['image_id'], building_id=_building(image),
                run_path=str(folder / 'run.json'), run_sha256=committed)


def _frame_result(folder, run, image, reused, committed):
    """Only published units supply class counts, even after a partial attempt."""
    code = run['exit_code']
    status = {0: 'completed', 1: 'failed', 2: 'unavailable', 130: 'interrupted'}[code]
    entry = _frame_link(folder, image, committed)
    results, rows, errors = {}, [], {}
    # A later worker may have changed an earlier frame, including an external link.
    issues = dict(_artifact_errors(folder, run))
    path = Path(entry['run_path'])
    try:
        if sha256(path) != committed:
            issues[None] = f'Frame record SHA-256 mismatch: {path}'
    except OSError as error:
        issues[None] = f'Cannot read frame record {path}: {error}'
    if None not in issues and 'metrics.json' in run['artifact_sha256']:
        summary = read_json(folder / 'metrics.json')
        results = {row['segmenter']: row for row in summary['methods']}
    for key in run.get('units', []):
        relative = f'units/{key}.json'
        name = run['unit_bindings'][key]['segmenter']
        diagnostic = _diagnostic_only(run, name)
        method = results.setdefault(name, dict(status='completed'))
        issue = issues.get(name, issues.get(None))
        if not issue:
            try:
                unit = _published_unit(folder, run, key)
            except (OSError, ValueError, KeyError, TypeError) as error:
                issue = f'{type(error).__name__}: {error}'
        if issue:
            errors[name] = issue
            results[name] = dict(status='failed', reason=issue)
            if not reused:
                for field in ('elapsed_seconds', 'peak_memory_bytes'):
                    results[name][field] = method.get(field)
            continue
        method.update(unit=relative, cache_key=unit['cache_key'], diagnostic_only=diagnostic,
                      artifact_sha256=unit['artifact_sha256'],
                      reused=reused or bool(unit.get('native_reused')))
        for row in unit['metrics']:
            rows.append(dict(row, image_id=image['image_id'], building_id=entry['building_id'],
                             segmenter=name, unit_id=key, diagnostic_only=diagnostic,
                             undefined_reason=_reason(row),
                             undefined_metrics=_undefined_metrics(row)))
    for name in _batch_methods(run):
        method = results.setdefault(name, dict(status=status, reason=run['reason']))
        method.setdefault('elapsed_seconds', None)
        method.setdefault('peak_memory_bytes', None)
    reason = run['reason']
    if errors and code != 130:
        status, code = 'failed', 1
        reason = dict(integrity=errors, comparison=reason)
    peaks = [r['peak_memory_bytes'] for r in results.values()
             if r.get('peak_memory_bytes') is not None]
    entry.update(status=status, reason=reason, exit_code=code, reused=reused and not errors,
                 records=run['records'] - len(errors),
                 rgb_sha256=run.get('rgb_sha256'), input_cache_key=run.get('input_cache_key'),
                 grid=run.get('grid'), validity_mask=run.get('validity_mask'),
                 elapsed_seconds=run['elapsed_seconds'],
                 peak_memory_bytes=max(peaks, default=None),
                 checkpoint_origin_audit=run.get('checkpoint_origin_audit'),
                 diagnostic_only=any(r.get('diagnostic_only') for r in results.values()),
                 methods=results)
    return entry, rows


def _unverified_frame(folder, child, image, committed, integrity_error):
    """Keep an attempted link without accepting any unverified scores or timing."""
    entry = _frame_link(folder, image, committed)
    reason = 'KeyboardInterrupt during final verification'
    if integrity_error or child['reason']:
        reason = dict(verification=reason, integrity=integrity_error, comparison=child['reason'])
    methods = {name: dict(status='interrupted', reason=reason, reused=False,
                          elapsed_seconds=None, peak_memory_bytes=None)
               for name in _batch_methods(child)}
    entry.update(status='interrupted', exit_code=130, reason=reason, records=0, reused=False,
                 methods=methods, diagnostic_only=False, elapsed_seconds=None,
                 peak_memory_bytes=None, checkpoint_origin_audit=None, grid=None,
                 input_cache_key=None, rgb_sha256=None, validity_mask=None)
    return entry


def _method_summary(frames, requested, name):
    results = [f['methods'][name] for f in frames]
    done = [f for f in frames if f['methods'][name]['status'] == 'completed']
    failed = sum(r['status'] == 'failed' for r in results)
    elapsed = [r['elapsed_seconds'] for r in results
               if r.get('elapsed_seconds') is not None and not r.get('reused')]
    peaks = [r['peak_memory_bytes'] for r in results
             if r.get('peak_memory_bytes') is not None and not r.get('reused')]
    return dict(segmenter=name, requested=requested, completed=len(done), frame_count=len(done),
                building_count=len({f['building_id'] for f in done} - {None}),
                failed=failed, failure_fraction=failed / requested,
                unavailable=sum(r['status'] in ('blocked', 'unavailable') for r in results),
                interrupted=sum(r['status'] == 'interrupted' for r in results),
                not_attempted=requested - len(results),
                reused=sum(r.get('reused', False) for r in results),
                diagnostic_only=any(r.get('diagnostic_only') for r in results),
                elapsed_seconds=sum(elapsed) if elapsed else None,
                peak_memory_bytes=max(peaks, default=None))


def _finish_batch(out, run, frames, rows, interrupted, started, diagnostics=None):
    requested = len(run['images'])
    counts = {s: sum(f['status'] == s for f in frames)
              for s in ('completed', 'unavailable', 'failed', 'interrupted')}
    counts.update(requested=requested, attempted=len(frames),
                  reused=sum(f['reused'] for f in frames))
    names = _batch_methods(run)
    methods = [_method_summary(frames, requested, name) for name in names]
    peaks = [r['peak_memory_bytes'] for r in methods if r['peak_memory_bytes'] is not None]
    if interrupted:
        status, code = 'interrupted', 130
    elif counts['failed']:
        status, code = 'incomplete', 1
    elif counts['completed'] != requested:
        status, code = 'incomplete', 2
    else:
        status, code = 'completed', 0
    reasons = {str(f['image_id']): f['reason'] for f in frames if f['reason']}
    if diagnostics and diagnostics['errors']:
        reasons['s2'] = diagnostics['errors']
        if not interrupted:
            status, code = 'incomplete', 1
    run.update(counts=counts, records=sum(f['records'] for f in frames),
               comparison_complete=code == 0,
               diagnostic_only=any(f['diagnostic_only'] for f in frames),
               peak_memory_bytes=max(peaks, default=None), reason=reasons or (
                   'KeyboardInterrupt' if interrupted else None))
    summary = _batch_metrics(rows, run['categories'], names)
    if diagnostics:
        summary['s2'] = diagnostics
    if 'visual_support' in run:
        comparison, exact = visual.comparison(run, frames, rows, YOLOE_METHODS)
        matched = {r['class_id'] for r in exact}
        categories = [r for r in run['categories'] if r['id'] in matched]
        comparison['exact_three_way'] = _batch_metrics(exact, categories, YOLOE_METHODS)
        summary['visual_comparison'] = comparison
    summary.update(status=status, counts=counts, frames=frames, methods=methods, classes=rows,
                   elapsed_seconds=time.monotonic() - started,
                   peak_memory_bytes=run['peak_memory_bytes'],
                   split=run['config']['selection']['split'],
                   diagnostic_only=run['diagnostic_only'], records=run['records'],
                   comparison_complete=run['comparison_complete'],
                   unknown_building_image_ids=[r['image_id'] for r in run['images']
                                               if not _building(r)])
    atomic_json(out / 'batch.json', summary)
    return status, code


def _resume_frames(run, event):
    """Read-only links. A new request can invalidate a result without damaging it."""
    if not run['resume_from']:
        return {}
    root = Path(run['resume_from'])
    previous = read_json(root / 'run.json')
    path = root / 'batch.json'
    if (previous.get('task') != 'S1-006' or previous.get('status') not in
            ('completed', 'interrupted', 'incomplete')):
        raise ValueError('Expected a finalized S1-006 batch for --resume-from')
    if sha256(path) != previous['artifact_sha256'].get('batch.json'):
        raise ValueError('Parent batch.json SHA-256 mismatch')
    if 's2_grid' in run and 's2_grid' in previous:
        contract = root / 'experiment_contract.json'
        if (sha256(contract) != previous['artifact_sha256'].get(contract.name)
                or read_json(contract)['s2_grid'] != previous['s2_grid']):
            raise ValueError('Parent S2 experiment contract mismatch')
    run['parent_run_sha256'] = sha256(root / 'run.json')
    for field in ('source_sha256', 'evaluation_sources', 'config_revision', 'input_config',
                  'dataset_provenance', 'ontology_sha256', 'preflight_sha256'):
        if previous.get(field) != run[field]:
            if field == 'dataset_provenance' and visual.same_inputs(previous, run):
                continue
            event('resume_invalidated', reason=f'{field} changed')
            return {}
    if previous['dataset_provenance'] != run['dataset_provenance']:
        run['rescore_dataset'] = previous['dataset_provenance']
        event('evaluation_invalidated', reason='Recheck labels on verified predictions')
    return {row['image_id']: row for row in read_json(path)['frames']}


def _can_rescore_unknown(batch, frame):
    """S2 and RNS can have complete native predictions before VAL labels arrive."""
    return ('rescore_dataset' in batch and ('s2_grid' in batch or 'rns_support' in batch)
            and frame['exit_code'] == 2 and frame['grid']['known_pixels'] == 0)


def _verified_frame(entry, batch, config, data, mask, checks):
    """Check every file against the linked commit without opening a writable parent Cache."""
    path = Path(entry['run_path'])
    if sha256(path) != entry['run_sha256']:
        raise ValueError(f'Frame record SHA-256 mismatch: {path}')
    saved = read_json(path)
    folder = path.parent
    key = entry['image_id']
    rescore_unknown = saved['status'] == 'incomplete' and _can_rescore_unknown(batch, saved)
    singleton = len(checks) == 1 and saved.get('queue_methods') == list(checks)
    if (not (rescore_unknown or (saved['status'] == 'completed' and (saved['comparison_complete'] or singleton)))
            or saved['records'] != len(checks) or saved['image'] != data.images[key]
            or saved['config_revision'] != digest(config) or saved['config'] != config
            or saved['source_sha256'] != batch['source_sha256']
            or saved['dataset_provenance'] != batch.get('rescore_dataset', data.metadata)):
        raise ValueError(f'Inconsistent parent frame for {key}')
    if saved.get('validity_mask') != mask:
        return None
    if sha256(batch['input_config']['path']) != batch['input_config']['sha256']:
        raise ValueError('Input config changed during batch preflight')
    for _, issue in _artifact_errors(folder, saved):
        raise ValueError(issue)
    for unit_id in saved['units']:
        _published_unit(folder, saved, unit_id)
    if digest(read_json(folder / 'preflight.json')['segmenters']) != batch['preflight_sha256']:
        raise ValueError(f'Inconsistent preflight for {key}')
    # Recheck dependencies outside the cache, including a training manifest
    # which might since have disappeared or become available.
    for check in checks.values():
        if check['kind'] == DINO:
            audit = _dino_audit(check, data.metadata)
            if digest(audit) != digest(saved['checkpoint_origin_audit']):
                return None
    arrays = _frame_arrays(data, key, config['selection']['valid_mask'], saved)
    rgb = arrays['rgb']
    marker = folder / 'cache/records' / (saved['input_cache_key'] + '.json')
    previous = read_json(marker)['spec']['arrays']
    if 'rescore_dataset' in batch:
        previous = dict(previous, packed=hash_array(arrays['packed']),
                        valid=hash_array(arrays['valid']))
    if previous != {k: hash_array(v) for k, v in arrays.items()}:
        return None
    if GLA not in checks:
        return saved
    gla = entry['methods'][GLA]
    marker = read_json(folder / 'cache/records' / (gla['cache_key'] + '.json'))
    layout = adapters.gla_clip.geometry(rgb.shape[:2])
    expected = hash_array(adapters.gla_clip._prepare(rgb, layout))
    if (marker['spec']['geometry'] != layout or marker['spec']['model_input_sha256'] != expected
            or marker['metadata']['method_metadata']['model_input_sha256'] != expected):
        return None
    return saved


def compare_batch(out, run, event, variants, vocabulary_key, *, store=None):
    started = time.monotonic()
    data, masks = _batch_selection(run)
    grid = None
    bank = support = None
    manifest = run['config']['selection'].get('yoloe_visual_support')
    frozen = run['config']['selection'].get('rns_support')
    if manifest or frozen:
        domain = run['config']['vocabularies']['domain']
        adapters._vocabulary(domain)
        head = _project_head(domain, run['categories'])
    if frozen and frozen['sha256']:
        support = rns.Support(data, head, run['images'], frozen)
        run['rns_support'] = support.plan
    if manifest:
        bank = visual.SupportBank(data, head, run['images'], manifest)
        run['visual_support'] = bank.plan
        run['support_forwards'] = bank.encodings
    if bank or support:
        targets = (bank or support).targets
        run['images'] = [dict(row, building_id=targets[row['image_id']]['building_group'])
                         for row in run['images']]
    checks = _frame_checks(run['config'], run['categories'], data.metadata,
                           variants, vocabulary_key)
    if bank:
        for name, condition in bank.conditions.items():
            checks[name] = dict(checks[YOLOE_REFINED], visual=condition)
            if not condition['active_channels']:
                checks[name].update(status='unavailable', reason='No class has enough examples')
    if frozen:
        checks['rns'] = rns.check(run['config'], head, support)
    run['preflight_sha256'] = digest(checks)
    if 's2_grid' in run:
        s2 = importlib.import_module('.2026-12-21_s2_grid', __package__)
        grid = s2.Diagnostics(out, run, data, masks, checks, event)
    if bank or grid or frozen:
        inputs = dict(bank.fingerprints.files) if bank else {}
        contract = dict(inputs=inputs, config_revision=run['config_revision'])
        if support:
            inputs.update(support.fingerprints.files)
            contract.update(rns_support=support.plan, preflight_sha256=run['preflight_sha256'])
        if bank:
            contract['support'] = bank.plan
        if grid:
            inputs.update(grid.fingerprints.files)
            contract.update(s2_grid=run['s2_grid'], preflight_sha256=run['preflight_sha256'])
        store.contract(contract)
    sources = run['environment']['source_sha256']
    run['evaluation_sources'] = {name: sources[name] for name in (
        'io.py', 'segmentation/data.py', 'segmentation/metrics.py',
        'semantic_training.py', 'methods/2026-10-14_semantic_dino.py')}
    if bank or support:
        run['evaluation_sources'][Path(visual.__file__).name] = sha256(visual.__file__)
        for name in ('history_features.py', '2026-10-14_temporal_experiment.py'):
            run['evaluation_sources'][name] = sources[name]
    previous = _resume_frames(run, event)
    if grid:
        grid.index_parent(previous.values())
    pending = []
    interrupted = False
    try:
        for index, image in enumerate(run['images'], 1):
            key = image['image_id']
            config = _single_config(run['config'], key)
            event('frame_started', image_id=key)
            old = previous.get(key)
            child, integrity_error = None, None
            if old and (old['status'] == 'completed' or (
                    old['status'] == 'unavailable' and old['records'] == len(checks)
                    and _can_rescore_unknown(run, old))):
                try:
                    child = _verified_frame(old, run, config, data, masks.get(key), checks)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    integrity_error = f'{type(error).__name__}: {error}'
                    event('integrity_failed', image_id=key, reason=integrity_error)
            replay = (old, child) if child and 'rescore_dataset' in run else None
            reused = child is not None and replay is None
            if reused:
                folder = Path(old['run_path']).parent
                event('frame_reused', image_id=key, run_path=old['run_path'])
            else:
                if old:
                    event('frame_retry', image_id=key, previous_status=old['status'],
                          previous_reason=old['reason'], previous_run=old['run_path'])
                folder = out / 'frames' / f'{index:06d}'
                child = _attempt_frame(folder, run, config, data, checks, masks.get(key),
                                       variants, vocabulary_key, bank, replay, support)
                run['inference_performed'] |= child['inference_performed']
            committed = old['run_sha256'] if reused else sha256(folder / 'run.json')
            pending.append((folder, child, image, reused, committed, integrity_error))
            event('frame_linked', image_id=key, run_path=str(folder / 'run.json'),
                  run_sha256=committed)
            if child['exit_code'] == 130:
                interrupted = True
                break
            if grid and not integrity_error:
                grid.shift(folder, child, old)
    except KeyboardInterrupt:
        interrupted = True

    # Read scores only after every attempted worker has released its resources.
    results = []
    try:
        affected = {}
        for source, label, names in ((bank, 'visual', visual.MODES), (support, 'rns', ('rns',))):
            if not source:
                continue
            try:
                source.fingerprints.verify()
            except (OSError, ValueError) as error:
                run[label + '_integrity_error'] = str(error)
                affected.update(dict.fromkeys(names, str(error)))
        for folder, child, image, reused, committed, integrity_error in pending:
            entry, metrics = _frame_result(folder, child, image, reused, committed)
            if affected:
                metrics = [r for r in metrics if r['segmenter'] not in affected]
                for name, reason in affected.items():
                    method = entry['methods'][name]
                    entry['records'] -= int(method['status'] == 'completed')
                    method.update(status='failed', reason=reason)
                integrity_error = ' | '.join(sorted(set(affected.values())))
            if integrity_error and child['exit_code'] != 130:
                entry.update(status='failed', exit_code=1,
                             reason=dict(integrity=integrity_error, retry=entry['reason']))
            results.append((entry, metrics))
            event('frame_' + entry['status'], image_id=image['image_id'], reason=entry['reason'],
                  run_path=entry['run_path'], run_sha256=entry['run_sha256'])
    except KeyboardInterrupt:
        interrupted = True
        # All pending children were already linked, including any after this one.
        for folder, child, image, _, committed, integrity_error in pending[len(results):]:
            entry = _unverified_frame(folder, child, image, committed, integrity_error)
            results.append((entry, []))
            event('frame_interrupted', image_id=image['image_id'], reason=entry['reason'],
                  run_path=entry['run_path'], run_sha256=committed)
    diagnostics = None
    if grid:
        try:
            diagnostics = grid.evaluate(results, interrupted)
        except KeyboardInterrupt:
            interrupted = True
    # S2 can detect a late change to linked S1 evidence. Pool only surviving rows.
    frames = [entry for entry, _ in results]
    rows = [row for _, metrics in results for row in metrics]
    return _finish_batch(out, run, frames, rows, interrupted, started, diagnostics)
