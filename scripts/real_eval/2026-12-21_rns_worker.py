"""Worker-only bridge to the pinned, unmodified Retrieve and Segment checkout."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import importlib
import importlib.metadata
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .robustness_common import digest, sha256
from .semantic_adapters import asset_fingerprint
from .semantic_cache import hash_array
from .semantic_worker import validate_rgb


rns = importlib.import_module('.2026-12-21_rns', __package__)
PACKAGES = ('core', 'datasets', 'helpers', 'mmcv_utils', 'mmseg_utils', 'models', 'segmentation')
# digest({relative_path: sha256(file)}) of main_eval, both configs and all Python in PACKAGES.
SOURCE = 'c15d18b587d9400b71ae6c76e041f618ee94c3547e005cc67799776bc48b65be'
SAM_SOURCES = {
    'sam2': '27b5c34d172b5f3beef1b2371085abc64eefc53674572a6484251b812f48f47c',
    'sam3': '365aed6ca5a1ccd728a22119f6ed4e3bd1ae2304bd43645481e61523d90d9f2f',
}
HIERA_CONFIG = 'configs/sam2.1_hiera_l.yaml'
HIERA_SHA256 = '1dbd6cb6dfebeaf588c7006ee222c6efbfa9049a7ad472a3cdfb2f5d919e8107'


class IntegrityError(ValueError):
    """The local files or modules disagree with the approved identity."""


def _offline(event, args):
    if (event == 'socket.__new__' and args[1] not in (-1, socket.AF_UNIX)
            or event in ('socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr')):
        raise PermissionError('RNS worker is offline')


def _checkout(root):
    revision = subprocess.check_output(
        ['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != rns.REVISION:
        raise IntegrityError(f'Wrong RNS revision {revision}')
    paths = [root / p for p in ('main_eval.py', 'configs/clip.yaml', 'configs/maskclip.yaml')]
    for name in PACKAGES:
        paths.extend((root / name).rglob('*.py'))
    if any(p.resolve() != p for p in paths):
        raise IntegrityError('RNS source path contains a symlink')
    files = {p.relative_to(root).as_posix(): sha256(p) for p in paths}
    if digest(files) != SOURCE:
        raise IntegrityError('RNS source or config digest differs from pinned revision')
    return files


def _asset(path, expected):
    path = Path(path).expanduser().resolve(strict=True)
    actual = sha256(path)
    if expected != actual:
        raise IntegrityError(f'Digest mismatch for {path.name}')
    return dict(path=str(path), sha256=actual)


def _proposal_assets(cfg, checked, root):
    variant = cfg.get('variant', 'patch')
    if variant == 'patch':
        return
    files = checked['files']
    files['sam'] = _asset(cfg['sam_checkpoint'], cfg['sam_sha256'])
    cfg['sam_checkpoint'] = files['sam']['path']
    if variant == 'sam21':
        package, revision = 'sam2', rns.REVISION
        files['sam_config'] = _asset(root / package / HIERA_CONFIG, HIERA_SHA256)
    else:
        package, revision = 'sam3', rns.SAM3_REVISION
        root = Path(cfg['sam3_root']).expanduser().resolve(strict=True)
        if subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                   text=True).strip() != revision:
            raise IntegrityError(f'Expected SAM3 revision {revision}')
        cfg['sam3_root'] = str(root)
        files['sam3_bpe'] = _asset(cfg['sam3_bpe'], cfg['sam3_bpe_sha256'])
        cfg['sam3_bpe'] = files['sam3_bpe']['path']
    paths = sorted((root / package).rglob('*.py'))
    if not paths:
        raise FileNotFoundError(f'Missing {package} source in {root}')
    hashes = {p.relative_to(root).as_posix(): sha256(p) for p in paths}
    if any(p.resolve() != p for p in paths) or digest(hashes) != SAM_SOURCES[package]:
        raise IntegrityError(f'{package} source differs from pinned revision')
    checked['sources'][package] = dict(
        root=str(root), revision=revision, sha256=digest(hashes),
        files=[dict(path=k, sha256=v) for k, v in hashes.items()])


@contextmanager
def _isolate_sam(torch):
    # Importing SAM3 also enables TF32 on Ampere. Preserve the patch control's math.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    precision = matmul.allow_tf32, cudnn.allow_tf32
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            matmul.allow_tf32, cudnn.allow_tf32 = precision


def _proposal_api(api, cfg, checked):
    protocol = rns.recipe(cfg.get('variant', 'patch'))
    api.cfg.model.backbones = protocol['backbones']
    api.cfg.method.mask_proposal_strategy = protocol['proposals']
    if protocol['variant'] == 'patch':
        return
    with _isolate_sam(api.torch):
        if protocol['variant'] == 'sam21':
            package = 'sam2'
            api.builder = importlib.import_module('sam2.build_sam')
            api.amg = importlib.import_module('sam2.automatic_mask_generator')
            if api.builder.compose(config_name=HIERA_CONFIG).model._target_ != (
                    'sam2.modeling.sam2_base.SAM2Base'):
                raise IntegrityError('Unexpected Hiera-L model configuration')
        else:
            package = 'sam3'
            sys.path.insert(0, cfg['sam3_root'])
            api.builder = importlib.import_module('sam3.model_builder')
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model.sam3_image import Sam3Image
            api.processor = Sam3Processor
            if not callable(getattr(Sam3Image, 'predict_inst', None)):
                raise ValueError('Local SAM3 lacks point-based predict_inst')
    source = checked['sources'][package]
    allowed = {Path(source['root']) / item['path'] for item in source['files']}
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] == package and getattr(module, '__file__', None):
            if Path(module.__file__).resolve() not in allowed:
                raise IntegrityError(f'Unexpected proposal package import {name}')


def _imports(root, files):
    # This process serves one RNS model only. CLIP opens configs/maskclip.yaml from cwd.
    sys.path.insert(0, str(root))
    os.chdir(root)
    modules = dict(main='main_eval', clip='models.clip_ovss.clip_ovss',
                   mask='models.maskclip.maskclip', test='mmseg_utils.apis.test',
                   core='core.rns', linear='core.TTA_models.Linear',
                   pipeline='mmseg_utils.datasets.pipelines.transforms',
                   transforms='datasets.transforms.transforms')
    api = SimpleNamespace(**{k: importlib.import_module(v) for k, v in modules.items()})
    loaded = {}
    for name, module in list(sys.modules.items()):
        if (name.split('.')[0] not in ('main_eval', *PACKAGES)
                or not getattr(module, '__file__', None)):
            continue
        path = Path(module.__file__).resolve()
        relative = name.replace('.', '/')
        if path == root / relative / '__init__.py':
            relative += '/__init__'
        relative += '.py'
        if path != root / relative or files.get(relative) != sha256(path):
            raise IntegrityError(f'Unexpected RNS import {name} from {path}')
        loaded[name] = str(path)
    if (not set(modules.values()) <= loaded.keys()
            or api.clip.RNS_Inference is not api.core.RNS_Inference
            or api.core.linear_layer is not api.linear.linear_layer):
        raise IntegrityError('Wrong RNS implementation loaded')
    return api, loaded


def _runtime(cfg, checked):
    sys.addaudithook(_offline)
    if cfg.get('device') != 'cuda:0':
        raise ValueError('RNS requires cuda:0 in an isolated single-GPU interpreter')
    root = Path(cfg['source_root']).expanduser().resolve(strict=True)
    files = _checkout(root)
    cfg['source_root'] = str(root)
    sources = checked['sources']['rns'] = dict(
        root=str(root), revision=rns.REVISION, sha256=digest(files),
        files=[dict(path=k, sha256=files[k]) for k in sorted(files)],
        configs={k: v for k, v in files.items() if k.endswith('.yaml')})
    assets = checked['files']
    assets['clip'] = _asset(cfg['clip_checkpoint'], cfg['clip_sha256'])
    cfg['clip_checkpoint'] = assets['clip']['path']
    _proposal_assets(cfg, checked, root)

    import cv2
    # Load the worker's CUDA runtime before GPU FAISS links against it.
    import torch
    import faiss
    import open_clip
    from omegaconf import OmegaConf
    from facade_change.segmentation.train import gpu_preflight

    versions = {p: importlib.metadata.version(p) for p in (
        'torch', 'torchvision', 'open-clip-torch', 'omegaconf', 'hydra-core', 'numpy')}
    versions['faiss'] = faiss.__version__
    versions['cv2'] = cv2.__version__
    sources.update(versions=versions, cuda=torch.version.cuda)
    pins = cfg['versions']
    if (not {'torch', 'torchvision', 'open-clip-torch', 'faiss'} <= pins.keys()
            or any(versions.get(k) != v for k, v in pins.items())):
        raise ValueError(f'RNS package versions disagree with local pins: {versions}')
    bpe = Path(open_clip.__file__).parent / 'bpe_simple_vocab_16e6.txt.gz'
    assets['bpe'] = _asset(bpe, cfg['bpe_sha256'])
    model_json = bpe.parent / 'model_configs/ViT-B-16.json'
    assets['model_config'] = dict(path=str(model_json), sha256=sha256(model_json))
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not hasattr(faiss, 'StandardGpuResources') or not hasattr(faiss, 'GpuIndexFlatIP')
            or faiss.get_num_gpus() < 1):
        raise RuntimeError('RNS requires CUDA and GPU FAISS GpuIndexFlatIP')
    sources.update(gpu=gpu_preflight('cuda:0')['name'], faiss_gpus=faiss.get_num_gpus())
    api, sources['loaded'] = _imports(root, files)
    api.torch = torch
    api.cfg = OmegaConf.load('configs/clip.yaml')
    mask = OmegaConf.load('configs/maskclip.yaml').model
    if (mask.clip_model != rns.RECIPE['model']
            or mask.decode_head.pretrained != rns.RECIPE['pretrained']
            or api.cfg.method.mask_proposal_strategy != rns.RECIPE['proposals']
            or api.cfg.support.images_per_class != rns.RECIPE['budget']
            or api.cfg.support.support_seed != rns.RECIPE['seed']
            or api.cfg.support.k != rns.RECIPE['k']
            or api.cfg.method.epochs != rns.RECIPE['steps']
            or not api.cfg.method.use_text or list(api.cfg.model.backbones) != ['CLIP']):
        raise IntegrityError('Expected OpenCLIP ViT-B/16 patch configuration')
    _proposal_api(api, cfg, checked)
    sources['parameters'] = OmegaConf.to_container(api.cfg, resolve=True)
    return api


def _prepare(config):
    checked = dict(ok=False, config=dict(config), errors=[], files={}, sources={},
                   implementation_version=sha256(__file__), downloads=False)
    try:
        api = _runtime(checked['config'], checked)
    except Exception as error:
        checked['errors'].append(f'{type(error).__name__}: {error}')
        checked['integrity_error'] = isinstance(error, IntegrityError)
        return checked, None
    checked['ok'] = True
    return checked, api


def preflight(config):
    return _prepare(config)[0]


@contextmanager
def _bind(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


@contextmanager
def _local_sam21(api, checkpoint):
    """Keep CLIP_OVSS's constructor, changing only its relative asset locations."""
    build, generator = api.builder.build_sam2, api.amg.SAM2AutomaticMaskGenerator

    def local(config, weights, *, device, apply_postprocessing):
        if (config != './sam2.1_hiera_l.yaml' or weights != './checkpoints/sam2.1_hiera_large.pt'
                or device != 'cuda' or apply_postprocessing is not False):
            raise IntegrityError('Unexpected upstream SAM 2.1 construction')
        with _isolate_sam(api.torch):
            return build(HIERA_CONFIG, checkpoint, device=device, apply_postprocessing=False)

    def automatic(model, **kwargs):
        protocol = rns.recipe('sam21')
        keys = ('points_per_side', 'points_per_batch', 'pred_iou_thresh',
                'stability_score_thresh', 'multimask_output')
        if kwargs != {key: protocol[key] for key in keys}:
            raise IntegrityError('Unexpected SAM 2.1 generator settings')
        with _isolate_sam(api.torch):
            return generator(model=model, **kwargs)

    with _bind(api.builder, 'build_sam2', local), \
            _bind(api.amg, 'SAM2AutomaticMaskGenerator', automatic):
        yield


class Sam3Proposals:
    """Project extension: one independent positive point per interactive SAM3 query."""

    def __init__(self, api, config):
        self.torch = api.torch
        self.protocol = rns.recipe('sam3')
        # The package loader only prints missing keys. Require both detector and
        # tracker weights so a text-only checkpoint cannot silently supply random masks.
        load = api.builder._load_checkpoint

        def checked(model, path):
            def complete(module, keys):
                if keys.missing_keys:
                    raise IntegrityError(f'Incomplete SAM3 checkpoint: {keys.missing_keys[:5]}')

            with model.register_load_state_dict_post_hook(complete):
                load(model, path)

        with _bind(api.builder, '_load_checkpoint', checked):
            self.model = api.builder.build_sam3_image_model(
                bpe_path=config['sam3_bpe'], checkpoint_path=config['sam_checkpoint'],
                enable_inst_interactivity=True, load_from_HF=False, device='cuda',
                eval_mode=True).requires_grad_(False)
        if self.model.inst_interactive_predictor is None:
            raise IntegrityError('SAM3 interactive predictor unavailable')
        self.processor = api.processor(self.model, device='cuda')

    def _process_batch(self, points, state):
        return self.model.predict_inst(
            state, point_coords=points[:, None, :], point_labels=np.ones((len(points), 1), int),
            multimask_output=False, return_logits=True, normalize_coords=True)

    def generate(self, image):
        from PIL import Image
        from torchvision.ops import nms

        height, width = image.shape[:2]
        points = rns.point_grid(height, width)
        batch = self.protocol['points_per_batch']
        proposals, boxes, scores = [], [], []
        # Sam3Processor reads width/height from PIL. An HWC ndarray is read as CHW.
        rgb = Image.fromarray(np.rint(image * 255).astype(np.uint8))
        with self.torch.inference_mode():
            state = self.processor.set_image(rgb)
            for offset in range(0, len(points), batch):
                logits, iou, _ = self._process_batch(points[offset:offset + batch], state)
                if (logits.shape != (batch, 1, height, width) or iou.shape != (batch, 1)
                        or not np.isfinite(logits).all() or not np.isfinite(iou).all()):
                    raise ValueError('Invalid SAM3 point prediction')
                for values, score in zip(logits[:, 0], iou[:, 0]):
                    if score <= self.protocol['pred_iou_thresh']:
                        continue
                    high, low = (values > 1).sum(), (values > -1).sum()
                    if not low or high / low < self.protocol['stability_score_thresh']:
                        continue
                    mask = values > 0
                    y, x = np.nonzero(mask)
                    boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
                    scores.append(float(score))
                    proposals.append(dict(segmentation=mask, area=int(mask.sum())))
        if not proposals:
            return []
        keep = nms(self.torch.tensor(boxes, dtype=self.torch.float32),
                   self.torch.tensor(scores), self.protocol['box_nms_thresh'])
        return [proposals[i] for i in keep.tolist()]


def _model(api, config, labels):
    load = api.mask.create_model_from_pretrained
    variant = config.get('variant', 'patch')

    def local(model, *, pretrained):
        if model != rns.RECIPE['model'] or pretrained != rns.RECIPE['pretrained']:
            raise IntegrityError('Unexpected OpenCLIP request')
        return load(model, pretrained=config['clip_checkpoint'])

    # Both MaskClipHead and MaskClip call the same loader. Keep their template tag intact.
    sam = _local_sam21(api, config['sam_checkpoint']) if variant == 'sam21' else nullcontext()
    with _bind(api.mask, 'create_model_from_pretrained', local), sam:
        model = api.main.build_model(api.cfg.model, class_names=labels, dataset_key='facade')
    if (not isinstance(model, api.clip.CLIP_OVSS)
            or not isinstance(model.clip_backbone, api.mask.MaskClip)):
        raise IntegrityError('Expected upstream CLIP_OVSS and MaskClip')
    model.device = 'cuda'
    model.apply_found = False
    if variant == 'sam3':
        with _isolate_sam(api.torch):
            model.mask_generator = Sam3Proposals(api, config)
    return model.cuda().eval().requires_grad_(False)


def _convert(api, rgb, scales, mask=None):
    scale, = scales
    sample = dict(img=rgb, scale=tuple(scale), seg_fields=[])
    if mask is not None:
        sample.update(gt_semantic_seg=mask, seg_fields=['gt_semantic_seg'])
    resized = api.pipeline.Resize(keep_ratio=True)(sample)
    return api.transforms.ImageToTensorV2(keys=['img'])(resized)


class Dataset:
    """In-memory dataset interface expected by create_support_set, including mutable img_infos."""

    reduce_zero_label = False

    def __init__(self, api, archive, support, labels):
        self.api, self.archive, self.support = api, archive, support
        self.CLASSES = labels
        self.img_infos = list(range(len(support)))
        self.channels = []

    def __len__(self):
        return len(self.img_infos)

    def __getitem__(self, index):
        slot = self.img_infos[index]
        rgb = validate_rgb(self.archive[f'train_{slot}'])
        mask = self.archive[f'map_{slot}']
        hashes = dict(rgb_sha256=hash_array(rgb), map_sha256=hash_array(mask))
        if (mask.shape != rgb.shape[:2] or mask.dtype != np.uint8
                or np.any((mask != 255) & (mask >= len(self.CLASSES)))
                or self.support[slot] != hashes):
            raise IntegrityError('RNS TRAIN input differs from frozen map')
        sample = _convert(self.api, rgb, self.api.cfg.support.scales, mask)
        meta = SimpleNamespace(data=dict(img_info=dict(filename=str(slot))))
        return dict(img=[sample['img']], gt_semantic_seg=[sample['gt_semantic_seg']],
                    img_metas=[meta])

    def validate(self, vocabulary):
        for sample in self:
            values = np.unique(sample['gt_semantic_seg'][0])
            self.channels.append(values[values != 255].tolist())
        missing = [v['category_id'] for c, v in enumerate(vocabulary)
                   if not any(c in row for row in self.channels)]
        if missing:
            raise Segmenter.MissingSupport(f'No TRAIN pixels after Resize for COCO IDs {missing}')

    def build(self, config, *, scales, split):
        if config is not None or split != 'support' or scales != self.api.cfg.support.scales:
            raise IntegrityError('Unexpected upstream dataset request')
        return self


class Trace:
    """Time the actual GPU index and observe classifier inputs, without replacing either."""

    def __init__(self, api, model, patch_hw, protocol):
        self.api, self.model, self.patch_hw = api, model, patch_hw
        self.protocol = protocol
        self.queries = int(np.prod(patch_hw)) if protocol['variant'] == 'patch' else None
        self.proposals, self.arrays = None, {}
        self.faiss = api.core.faiss
        self.neighbors = self.fit_rows = self.fit_samples = None
        self.steps = 0
        self.seconds = dict(support=None, index=None, search=None, fit=None, prediction=None)

    def clock(self):
        self.api.torch.cuda.synchronize()
        return perf_counter()

    def StandardGpuResources(self):
        self.index_start = self.clock()
        return self.faiss.StandardGpuResources()

    def GpuIndexFlatIP(self, resources, dim):
        self.index = self.faiss.GpuIndexFlatIP(resources, dim)
        return self

    def add(self, bank):
        self.index.add(bank)
        self.seconds['index'] = self.clock() - self.index_start

    def _generate(self, image):
        if (image.dtype != np.float32 or not np.array_equal(image, self.rgb)
                or image.min() < 0 or image.max() > 1):
            raise IntegrityError('Generator input differs from the resized RGB')
        generator = self.model.mask_generator
        process = generator._process_batch
        batches = []

        def observe(points, *args, **kwargs):
            batches.append(points.copy())
            return process(points, *args, **kwargs)

        started = self.clock()
        with _isolate_sam(self.api.torch), _bind(generator, '_process_batch', observe):
            proposals = self.generate(image)
        self.seconds['generate'] = self.clock() - started
        hw = image.shape[:2]
        size = self.protocol['points_per_batch']
        if [len(b) for b in batches] != [size] * (1024 // size):
            raise IntegrityError('Unexpected RNS automatic point batches')
        points = np.concatenate(batches)
        if (points.shape != (1024, 2)
                or not np.allclose(points, rns.point_grid(*hw), rtol=0, atol=1e-5)):
            raise IntegrityError('Unexpected RNS base-layer point coordinates')
        masks = np.empty((len(proposals), *hw), bool)
        for index, proposal in enumerate(proposals):
            mask = proposal['segmentation']
            if mask.dtype != bool or mask.shape != hw or proposal['area'] != mask.sum():
                raise ValueError('Invalid RNS automatic mask or area')
            masks[index] = mask
        self.expected, unassigned = rns.region_map(masks)
        self.arrays.update(masks=masks, points=points)
        self.proposals = dict(points=len(points), batches=[len(b) for b in batches],
                              raw_masks=len(masks), unassigned_pixels=unassigned,
                              masks_sha256=hash_array(masks), points_sha256=hash_array(points))
        return proposals

    def _propose(self, model, image, features):
        if list(features.shape[-2:]) != self.patch_hw or min(image.shape[-2:]) <= 1:
            raise ValueError('Unsupported RNS mask or feature geometry')
        started = self.clock()
        self.generate = model.mask_generator.generate
        # The pinned routine otherwise reads SAM_Masks/clip/facade/00001.npy
        # and saves pickled dictionaries. Give it a private empty cwd and discard
        # the positional save. Only numeric, content-bound arrays leave the worker.
        previous = Path.cwd()
        numeric = SimpleNamespace(zeros=np.zeros, unique=np.unique, save=lambda *a, **kw: None)
        with TemporaryDirectory() as scratch, _bind(self.api.core, 'np', numeric), \
                _bind(model.mask_generator, 'generate', self._generate):
            try:
                os.chdir(scratch)
                pooled, regions = self.api.core.propose_masks(model, image, features)
            finally:
                os.chdir(previous)
        region_map = regions.detach().cpu().numpy()
        if (self.proposals is None or not np.array_equal(region_map, self.expected)
                or pooled.shape != (1, features.shape[1], int(region_map.max()) + 1)
                or not self.api.torch.isfinite(pooled).all()):
            raise IntegrityError('Unexpected RNS region pooling or remapping')
        self.queries = pooled.shape[-1]
        self.arrays['region_map'] = region_map
        self.proposals.update(regions=self.queries, region_map_sha256=hash_array(region_map))
        self.seconds['propose_and_pool'] = self.clock() - started
        return pooled, regions

    def search(self, features, k):
        if self.queries is None or len(features) != self.queries:
            raise IntegrityError('RNS retrieval does not match actual query count')
        started = self.clock()
        similarities, indices = self.index.search(features, k)
        self.seconds['search'] = self.clock() - started
        del self.index
        rows = indices.detach().cpu().numpy()
        if (rows.dtype.kind not in 'iu' or rows.shape != (self.queries, k)
                or k != rns.RECIPE['k'] or not rows.size or np.any(rows < 0)
                or np.any(rows >= len(self.model.support_vlm_feats))
                or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0)
                or not self.api.torch.isfinite(self.model.support_vlm_feats).all(1)[indices].all()
                or not self.api.torch.isfinite(similarities).all()):
            raise ValueError('Empty or invalid RNS retrieval')
        self.neighbors = rows.copy()
        return similarities, indices

    def classifier(self, **kwargs):
        if self.neighbors is None or self.steps:
            raise IntegrityError('Expected one fresh RNS classifier after retrieval')
        self.fit_start = self.clock()
        layer = self.api.linear.linear_layer(**kwargs)
        layer.register_forward_pre_hook(self._observe)
        return layer

    def _observe(self, layer, inputs):
        if layer.training:
            torch = self.api.torch
            if not torch.is_grad_enabled():
                raise RuntimeError('RNS fit needs gradients')
            if not self.steps:
                # The pinned route has no dropped classes. Check the actual leading fit
                # features against the ordered unique rows before publishing their IDs.
                self.fit_rows = np.unique(self.neighbors)
                bank = self.model.support_vlm_feats
                observed = inputs[0][:len(self.fit_rows)]
                if (not torch.isfinite(observed).all()
                        or not torch.equal(observed, bank[self.fit_rows])):
                    raise IntegrityError('Classifier inputs differ from retrieved support')
                self.fit_samples = len(inputs[0])
            self.steps += 1
        else:
            self.prediction_start = self.clock()
            self.seconds['fit'] = self.prediction_start - self.fit_start

    def infer(self, image, meta):
        core = self.api.core
        proposal = (_bind(self.api.test, 'propose_masks', self._propose)
                    if self.protocol['variant'] != 'patch' else nullcontext())
        with _bind(core, 'faiss', self), _bind(core, 'linear_layer', self.classifier), proposal:
            output = self.api.test.inference(self.model, image, meta, rescale=True)
        if self.steps != rns.RECIPE['steps'] or self.seconds['fit'] is None:
            raise IntegrityError('Upstream did not fit and evaluate a fresh 700-step classifier')
        # inference returns final probabilities on ori_shape. Same decision as simple_test.
        winner = output.argmax(dim=1)
        self.seconds['prediction'] = self.clock() - self.prediction_start
        if output.ndim != 4 or output.shape[0] != 1 or output.dtype != self.api.torch.float32:
            raise ValueError('Expected one float32 RNS prediction')
        return output[0].detach().cpu().numpy(), winner[0].cpu().numpy()


class Segmenter:
    class MissingSupport(RuntimeError):
        """Missing TRAIN class in the actual upstream geometry."""

    def __init__(self, config, vocabulary):
        checked, self.api = _prepare(config)
        if not checked['ok']:
            raise RuntimeError(' | '.join(checked['errors']))
        if asset_fingerprint(checked) != config['s1_assets_sha256']:
            raise IntegrityError('RNS assets or environment changed after preflight')
        self.config, self.vocabulary = config, vocabulary
        self.labels = [v['prompts'][0] for v in vocabulary]
        self.metadata = dict(provenance=checked, prompt_texts=self.labels)
        self.model = None

    def predict_rns(self, rgb, archive):
        api, torch = self.api, self.api.torch
        if self.model is not None or torch.is_inference_mode_enabled():
            raise RuntimeError('Each RNS target requires a fresh worker with gradients')
        protocol = rns.recipe(self.config.get('variant', 'patch'))
        random.seed(protocol['seeds']['python'])
        np.random.seed(protocol['seeds']['numpy'])
        torch.manual_seed(protocol['seeds']['torch'])
        started = perf_counter()
        data = Dataset(api, archive, self.config['support'], self.labels)
        data.validate(self.vocabulary)
        validation_seconds = perf_counter() - started
        self.model = model = _model(api, self.config, self.labels)
        sample = _convert(api, rgb, api.cfg.test.scales)
        image = sample['img'].unsqueeze(0).cuda()
        meta = SimpleNamespace(data=[[dict(img_shape=sample['img_shape'], ori_shape=rgb.shape)]])
        grid = [(n + 15) // 16 for n in image.shape[-2:]]
        pixels = sample['img'].permute(1, 2, 0).numpy()
        geometry = dict(native_hw=list(rgb.shape[:2]), resized_hw=list(pixels.shape[:2]),
                        order='RGB', dtype=str(pixels.dtype), minimum=float(pixels.min()),
                        maximum=float(pixels.max()), resized_sha256=hash_array(pixels))
        trace = Trace(api, model, grid, protocol)
        started = trace.clock()
        with _bind(api.main, 'build_seg_dataset', data.build):
            try:
                # Calls the authors' sampler, slide_feat_extract, pooling and set_class_embeddings.
                api.main.create_support_set(api.cfg, 'facade', model)
            except SystemExit as error:
                raise RuntimeError(f'RNS support selection exited with {error.code}') from error
        trace.seconds['support'] = validation_seconds + (trace.clock() - started)
        selected = [dict(index=int(i), channels=data.channels[i]) for i in data.img_infos]
        presence = model.labels_per_support_image
        valid = torch.isfinite(model.support_vlm_feats).all(dim=1)
        if (not selected or model.drop_classes.numel()
                or not torch.equal(valid, presence.flatten())
                or presence.tolist() != [[j in row['channels'] for j in range(len(self.labels))]
                                          for row in selected]):
            raise IntegrityError('RNS support bank does not match selected TRAIN labels')
        trace.rgb = pixels
        scores, winner = trace.infer(image, meta)
        return dict(scores=scores, score_kind=rns.SCORE,
                    class_names=[v['name'] for v in self.vocabulary],
                    extra_arrays=dict(argmax=winner, neighbors=trace.neighbors,
                                      fit_rows=trace.fit_rows, **trace.arrays),
                    metadata=dict(rgb_sha256=hash_array(rgb), support=data.support,
                                  protocol=protocol, geometry=geometry, proposals=trace.proposals,
                                  selected=selected, patch_hw=grid, steps=trace.steps,
                                  fit_samples=trace.fit_samples, seconds=trace.seconds))

    def close(self):
        self.model = None
