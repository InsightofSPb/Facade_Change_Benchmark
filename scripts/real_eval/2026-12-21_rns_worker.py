"""Worker-only bridge to the pinned, unmodified Retrieve and Segment checkout."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import importlib.metadata
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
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

    import cv2
    import faiss
    import open_clip
    import torch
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


def _model(api, checkpoint, labels):
    load = api.mask.create_model_from_pretrained

    def local(model, *, pretrained):
        if model != rns.RECIPE['model'] or pretrained != rns.RECIPE['pretrained']:
            raise IntegrityError('Unexpected OpenCLIP request')
        return load(model, pretrained=checkpoint)

    # Both MaskClipHead and MaskClip call the same loader. Keep their template tag intact.
    with _bind(api.mask, 'create_model_from_pretrained', local):
        model = api.main.build_model(api.cfg.model, class_names=labels, dataset_key='facade')
    if (not isinstance(model, api.clip.CLIP_OVSS)
            or not isinstance(model.clip_backbone, api.mask.MaskClip)):
        raise IntegrityError('Expected upstream CLIP_OVSS and MaskClip')
    model.device = 'cuda'
    model.apply_found = False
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

    def __init__(self, api, model, patch_hw):
        self.api, self.model, self.patch_hw = api, model, patch_hw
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

    def search(self, features, k):
        started = self.clock()
        similarities, indices = self.index.search(features, k)
        self.seconds['search'] = self.clock() - started
        del self.index
        rows = indices.detach().cpu().numpy()
        if (rows.dtype.kind not in 'iu' or rows.shape != (int(np.prod(self.patch_hw)), k)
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
        with _bind(core, 'faiss', self), _bind(core, 'linear_layer', self.classifier):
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
        seed = rns.RECIPE['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        started = perf_counter()
        data = Dataset(api, archive, self.config['support'], self.labels)
        data.validate(self.vocabulary)
        validation_seconds = perf_counter() - started
        self.model = model = _model(api, self.config['clip_checkpoint'], self.labels)
        sample = _convert(api, rgb, api.cfg.test.scales)
        image = sample['img'].unsqueeze(0).cuda()
        meta = SimpleNamespace(data=[[dict(img_shape=sample['img_shape'], ori_shape=rgb.shape)]])
        grid = [(n + 15) // 16 for n in image.shape[-2:]]
        trace = Trace(api, model, grid)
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
        scores, winner = trace.infer(image, meta)
        return dict(scores=scores, score_kind=rns.SCORE,
                    class_names=[v['name'] for v in self.vocabulary],
                    extra_arrays=dict(argmax=winner, neighbors=trace.neighbors,
                                      fit_rows=trace.fit_rows),
                    metadata=dict(rgb_sha256=hash_array(rgb), support=data.support,
                                  selected=selected, patch_hw=grid, steps=trace.steps,
                                  fit_samples=trace.fit_samples, seconds=trace.seconds))

    def close(self):
        self.model = None
