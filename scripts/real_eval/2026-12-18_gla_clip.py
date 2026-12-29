"""One pinned GLA-CLIP recipe. Model imports are confined to the isolated worker."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .robustness_common import digest
from .semantic_cache import hash_array


REVISION = '63d674626cb1ddc566e3177b9cb5b2dc7a212158'
MYUTILS_SHA256 = '282ba29b8c76dc3b7b94952b02495db7011eb01429a9e42e562554f99a02b8f1'
DINO_REVISION = '7c446df5b9f45747937fb0d72314eb9f7b66930a'
CLIP_SHA256 = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
CLIP_URL = f'https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/ViT-B-16.pt'
BPE = 'open_clip/bpe_simple_vocab_16e6.txt.gz'
SCORE = 'query_softmax_class_max'
RULE = 'exclusive argmax, first domain channel on ties, no threshold or background'
# configs/base_config.py + cfg_voc20.py and cfg.ModelConfig defaults used by predict.sh.
MODEL = dict(type='GLA_CLIPSegmentation', model_type='ViT-B/16', clip_type='openai',
             vfm_model='dino', scale=336, slide_crop=224, slide_stride=112,
             logit_scale=40, prob_thd=0., bg_idx=0, beta=1.2, gamma=3.,
             temperature=1., cutting_hp=0.)
LAUNCH = dict(CLIP_type='ProxyCLIP', KV_token_extension=True, proxy_sim=True,
              token_norm=True, mini_iters=2, initial_crit_pos=.6, smoothing=False,
              dynamic_beta=True, beta_alpha=.3, dynamic_gamma=True, gamma_alpha=30.)
PROCESS = dict(scale_wh=[2048, MODEL['scale']], keep_ratio=True, resize='cv2.INTER_LINEAR',
               color='RGB input, bypass upstream BGR to RGB conversion',
               mean=[122.771, 116.746, 104.094], std=[68.501, 66.632, 70.323],
               dino=dict(undo_mean=[.48145466, .4578275, .40821073],
                         undo_std=[.26862954, .26130258, .27577711],
                         mean=[.485, .456, .406], std=[.229, .224, .225]),
               crop=MODEL['slide_crop'], stride=MODEL['slide_stride'], pad_multiple=56,
               pad='symmetric zero after normalization, extra pixel on right/bottom',
               restoration='mean window logits then bilinear to ori_shape, align_corners=False',
               native_to_resized='(pixel + 0.5) * scale_xy - 0.5')
RECIPE = dict(revision=REVISION, model=MODEL, launch=LAUNCH, lbl_size=[28, 28],
              dino_revision=DINO_REVISION, auxiliary='dino_vitb8', precision='fp16',
              fare=False, checkpoint=None,
              config='configs/cfg_voc20.py', processing=PROCESS, decision=RULE,
              prompts='openai_imagenet_template', score=SCORE, downloads=False)
PATHS = ('worker_python', 'source_root', 'clip_checkpoint', 'dino_source_root',
         'dino_checkpoint')


def queries(vocabulary):
    """Mirror get_cls_idx, keeping names separate from the actual model queries."""
    lines, texts, channels = [], [], []
    for channel, row in enumerate(vocabulary):
        words = row['prompts']
        for text in words:
            if (not text.isprintable() or text != text.strip() or ';' in text):
                raise ValueError('Ambiguous GLA-CLIP prompt serialization')
        lines.append('; '.join(words))
        texts.extend(words)
        channels.extend([channel] * len(words))
    normalized = {' '.join(text.casefold().split()) for text in texts}
    if not texts or len(normalized) != len(texts):
        raise ValueError('GLA-CLIP needs distinct ordered prompts')
    return '\n'.join(lines) + '\n', texts, channels


def _checkout(root, revision, paths):
    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                           stderr=subprocess.PIPE).strip()
        except subprocess.CalledProcessError as exc:
            raise ValueError(f'Cannot verify {root}: {exc.stderr.strip()}') from exc

    if (git('rev-parse', '--show-toplevel') != str(root)
            or git('rev-parse', 'HEAD') != revision
            or git('status', '--porcelain', '--', *paths)):
        raise ValueError(f'Expected clean local sources at {revision} in {root}')
    git('ls-files', '--error-unmatch', '--', *paths)


def _check_installation(root, dino, checked):
    from .semantic_adapters import _file_info

    _checkout(root, REVISION, ['open_clip', BPE, 'prompts', 'cfg.py', 'myutils.py',
                                'gla_clip_segmentor.py', 'configs', 'eval.py', 'predict.sh'])
    _checkout(dino, DINO_REVISION, ['hubconf.py', 'vision_transformer.py', 'utils.py'])
    if checked['files']['clip_checkpoint']['sha256'] != CLIP_SHA256:
        raise ValueError('Expected the published OpenAI ViT-B/16 checkpoint SHA-256')
    # Discover packages without importing model code or initializing CUDA.
    modules = ('torch', 'torchvision', 'mmengine', 'mmcv', 'mmseg', 'timm', 'ftfy',
               'regex', 'numpy', 'cv2', 'PIL', 'ipdb', 'matplotlib', 'openpyxl', 'scipy', 'tqdm')
    distributions = {'mmseg': ('mmsegmentation',), 'PIL': ('Pillow',),
                     'cv2': ('opencv-python', 'opencv-python-headless',
                             'opencv-contrib-python', 'opencv-contrib-python-headless')}
    versions = {}
    for name in modules:
        spec = importlib.util.find_spec(name)
        packages = distributions.get(name, (name,))
        for package in packages:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue
        if not spec or not spec.origin or versions.keys().isdisjoint(packages):
            raise ImportError(f'Missing or unversioned GLA-CLIP dependency: {name}')
        checked['files']['python_' + name] = _file_info(spec.origin)
    environment = dict(python=sys.version, packages=versions, executable=sys.executable)
    checked['sources']['environment'] = dict(environment, sha256=digest(environment))


def resources(checked):
    from .semantic_adapters import _file_info, _source_info

    cfg, files = checked['config'], checked['files']
    for key in PATHS[1:]:
        path = Path(cfg[key]).expanduser()
        if not path.is_absolute():
            raise ValueError(f'GLA-CLIP requires an absolute local {key}')
        cfg[key] = str(path.resolve(strict=True))
    root, dino = Path(cfg['source_root']), Path(cfg['dino_source_root'])
    files.update(loader=_file_info(__file__), worker_python=_file_info(sys.executable),
                 clip_checkpoint=_file_info(cfg['clip_checkpoint']),
                 dino_checkpoint=_file_info(cfg['dino_checkpoint']),
                 bpe=_file_info(root / BPE), tokenizer=_file_info(root / 'open_clip/tokenizer.py'),
                 templates=_file_info(root / 'prompts/imagenet_template.py'),
                 launch=_file_info(root / 'predict.sh'))
    if files['dino_checkpoint']['sha256'] != cfg.get('dino_sha256'):
        raise ValueError('Expected trusted dino_sha256 for dino_vitbase8_pretrain.pth')
    checked['sources']['gla_clip'] = _source_info(root, [
        'open_clip', 'prompts', 'cfg.py', 'myutils.py', 'gla_clip_segmentor.py',
        'configs/base_config.py', RECIPE['config'], 'eval.py'])
    checked['sources']['dino'] = _source_info(
        dino, ['hubconf.py', 'vision_transformer.py', 'utils.py'])
    checked['recipe'] = RECIPE
    _check_installation(root, dino, checked)


def geometry(shape):
    """Audit the authors' shifted final windows. Never crop model inputs here."""
    h, w = shape
    long_side, short_side = PROCESS['scale_wh']
    scale = min(long_side / max(h, w), short_side / min(h, w))
    rh, rw = int(h * scale + .5), int(w * scale + .5)
    crop, stride = PROCESS['crop'], PROCESS['stride']

    def axis(n):
        length = min(n, crop)
        pad = -length % PROCESS['pad_multiple']
        if length + pad != crop:
            raise ValueError('GLA-CLIP short axis incompatible with the upstream token grid')
        end = n - length
        offsets = [min(i, end) for i in range(0, end + stride, stride)]
        return [(i, i + length) for i in offsets], [pad // 2, pad - pad // 2]

    rows, tb = axis(rh)
    cols, lr = axis(rw)
    return dict(ori_shape=[h, w], resized_hw=[rh, rw], scale_xy=[rw / w, rh / h],
                grid_hw=[len(rows), len(cols)], window_pad_lrtb=lr + tb,
                windows_xyxy=[[x, y, x2, y2] for y, y2 in rows for x, x2 in cols])


def _prepare(rgb, layout):
    import cv2

    h, w = layout['resized_hw']
    # Input already has the channel order produced by SegDataPreProcessor.bgr_to_rgb.
    value = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    value -= np.asarray(PROCESS['mean'], np.float32)
    value /= np.asarray(PROCESS['std'], np.float32)
    return np.ascontiguousarray(value.transpose(2, 0, 1)[None])


@contextmanager
def _local_weights(torch, openai, hubconf, config):
    """Only replace the two named weight resolvers, only during construction."""
    consumed = []

    def clip_file(url, cache_dir=None):
        if url != CLIP_URL or 'clip' in consumed:
            raise ValueError('Unexpected OpenAI weight request')
        consumed.append('clip')
        return config['clip_checkpoint']

    def local_dino(repo, name):
        if (repo, name) != ('facebookresearch/dino:main', 'dino_vitb8') or 'dino' in consumed:
            raise ValueError('Unexpected Torch Hub request')
        consumed.append('dino')
        model = hubconf.dino_vitb8(pretrained=False)
        reader = importlib.import_module('facade_change.segmentation.2026-12-29_clip_weights')
        state = reader.load(torch, config['dino_checkpoint'])
        model.load_state_dict(state, strict=True)
        return model

    original = openai.download_pretrained_from_url, torch.hub.load
    try:
        openai.download_pretrained_from_url, torch.hub.load = clip_file, local_dino
        yield
        if consumed != ['clip', 'dino']:
            raise RuntimeError('GLA-CLIP did not consume both verified checkpoints')
    finally:
        openai.download_pretrained_from_url, torch.hub.load = original


def prepare_myutils(root):
    """The pinned myutils imports sdp_kernel but never calls it. Torch 1.12 lacks it."""
    import torch

    cuda = torch.backends.cuda
    if hasattr(cuda, 'sdp_kernel') or 'myutils' in sys.modules:
        return
    path = Path(root).resolve() / 'myutils.py'
    spec = importlib.util.find_spec('myutils')
    if (not spec or not spec.origin or Path(spec.origin).resolve() != path
            or hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != MYUTILS_SHA256):
        raise ImportError('Expected the pinned GLA-CLIP myutils.py for Torch 1.12')
    # This runs only during import in the isolated worker. No attention fallback.
    cuda.sdp_kernel = None
    try:
        helper = importlib.import_module('myutils')
        del helper.sdp_kernel
    finally:
        del cuda.sdp_kernel


def _load(config, path, texts, channels):
    """Worker only. Do not import the benchmark, its runner or dataset definitions."""
    root, dino = Path(config['source_root']), Path(config['dino_source_root'])
    device = config['device']
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MPLBACKEND='Agg')
    sys.path[:0] = [str(root), str(dino)]

    def offline(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
            raise RuntimeError('Network access disabled in the GLA-CLIP worker')

    sys.addaudithook(offline)
    import torch
    from mmseg.structures import SegDataSample

    def local(name, expected):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != expected:
            raise ImportError(f'Unexpected module location for {name}')
        return module

    cfg = local('cfg', root / 'cfg.py')
    prepare_myutils(root)
    segmentor = local('gla_clip_segmentor', root / 'gla_clip_segmentor.py')
    local('myutils', root / 'myutils.py')
    local('prompts.imagenet_template', root / 'prompts/imagenet_template.py')
    local('open_clip', root / 'open_clip/__init__.py')
    openai = local('open_clip.openai', root / 'open_clip/openai.py')
    for name in ('factory', 'model', 'transformer', 'tokenizer'):
        local('open_clip.' + name, root / 'open_clip' / (name + '.py'))
    if (Path(segmentor.tokenizer.default_bpe()).resolve() != root / BPE
            or len(segmentor.openai_imagenet_template) != 80):
        raise ValueError('Unexpected GLA-CLIP BPE or prompt templates')
    hubconf = local('hubconf', dino / 'hubconf.py')
    local('vision_transformer', dino / 'vision_transformer.py')
    local('utils', dino / 'utils.py')
    if segmentor.get_cls_idx(str(path)) != (texts, channels):
        raise ValueError('Upstream GLA-CLIP prompt order changed')
    settings = cfg.ModelConfig(**MODEL, name_path=str(path), device=device, lbl_size=(28, 28))
    # eval.py assigns dynamic settings after creating the dataclass.
    for name, value in LAUNCH.items():
        setattr(settings, name, value)
    with _local_weights(torch, openai, hubconf, config):
        model = segmentor.GLA_CLIPSegmentation(
            settings.clip_type, settings.model_type, settings.vfm_model, str(path),
            device=torch.device(device), model_cfg=settings)
    model.eval().to(device)
    if (model.vfm.patch_embed.patch_size != 8 or tuple(model.clip.visual.patch_size) != (16, 16)
            or model.prob_thd != 0 or model.logit_scale != MODEL['logit_scale']):
        raise ValueError('Incompatible GLA-CLIP model or scoring defaults')
    return model, lambda value: torch.from_numpy(value).to(device), SegDataSample


def _winners(scores, vocabulary):
    if scores.ndim != 3 or scores.shape[0] != len(vocabulary) or scores.dtype.kind != 'f':
        raise ValueError('Expected GLA-CLIP floating point class scores')
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Invalid GLA-CLIP scores')
    # Alias maxima can sum to less than one. The original query softmax must fit.
    counts = np.array([len(row['prompts']) for row in vocabulary], np.float32)
    if ((scores.sum(axis=0) > 1.002).any()
            or (np.einsum('c,chw->hw', counts, scores) < .998).any()):
        raise ValueError('Inconsistent GLA-CLIP query softmax maxima')
    ties = (scores == scores.max(axis=0)).sum(axis=0) > 1
    return scores.argmax(axis=0), int(ties.sum())


class Segmenter:
    def __init__(self, config, vocabulary):
        self.device = config['device']
        self.vocabulary = vocabulary
        self.names = [row['name'] for row in vocabulary]
        serialized, texts, channels = queries(vocabulary)
        with tempfile.TemporaryDirectory(prefix='facade-gla-') as folder:
            path = Path(folder) / 'classes.txt'
            path.write_text(serialized, encoding='utf-8')
            self.model, self.tensor, self.sample = _load(config, path, texts, channels)
        self.metadata = dict(recipe=RECIPE, class_names=self.names, prompt_texts=texts,
                             query_channels=channels, vocabulary_sha256=digest(vocabulary))

    def predict(self, rgb):
        from .semantic_adapters import _numpy
        from .semantic_worker import validate_rgb

        layout = geometry(validate_rgb(rgb).shape[:2])
        value = _prepare(rgb, layout)
        input_hash = hash_array(value)
        meta = dict(ori_shape=rgb.shape[:2], img_path='frame.png')
        sample = self.sample(metainfo=meta)
        result, = self.model.predict(self.tensor(value), [sample])
        cfg = self.model.model_cfg
        if (not np.array_equal(_numpy(self.model.query_idx), self.metadata['query_channels'])
                or self.model.num_queries != len(self.metadata['prompt_texts'])
                or self.model.num_classes != len(self.names)):
            raise ValueError('GLA-CLIP query order or class count changed')
        # Authors store (x1, x2, y1, y2), not XYXY. Check every actual window.
        windows = [[x, y, x2, y2] for x, x2, y, y2 in cfg.bbox_list]
        if (windows != layout['windows_xyxy'] or [cfg.img_h, cfg.img_w] != layout['resized_hw']
                or [cfg.h_grids, cfg.w_grids] != layout['grid_hw']):
            raise ValueError('Unexpected GLA-CLIP window grid')
        if not hasattr(result, 'seg_logits'):
            raise ValueError('Missing native GLA-CLIP seg_logits class scores')
        scores = _numpy(result.seg_logits.data)
        labels = _numpy(result.pred_sem_seg.data)
        if scores.dtype.kind != 'f' or scores.shape != (len(self.names), *rgb.shape[:2]):
            raise ValueError('Expected native GLA-CLIP float scores on the original grid')
        scores = scores.astype(np.float32, copy=False)
        winner, ties = _winners(scores, self.vocabulary)
        if labels.dtype.kind not in 'iu' or not np.array_equal(labels, winner[None]):
            raise ValueError('GLA-CLIP hard labels differ from the no-threshold argmax')
        details = dict(geometry=layout, rgb_sha256=hash_array(rgb), tie_pixels=ties,
                       model_input_sha256=input_hash, exclusive=True)
        if self.device != 'cpu':
            import torch
            details['peak_memory_bytes'] = torch.cuda.max_memory_allocated(self.device)
        return dict(scores=scores, class_names=self.names, score_kind=SCORE, metadata=details,
                    extra_arrays=dict(winner=labels[0].astype(np.int32)))

    def close(self):
        self.model = None


def verify(native, rgb, vocabulary):
    """Validate the worker reply before the comparison publishes a native unit."""
    _, texts, channels = queries(vocabulary)
    meta = native['metadata']
    layout = geometry(rgb.shape[:2])
    if (meta.get('recipe') != RECIPE or meta.get('query_channels') != channels
            or meta.get('prompt_texts') != texts
            or meta.get('vocabulary_sha256') != digest(vocabulary)
            or meta.get('rgb_sha256') != hash_array(rgb)
            or meta.get('geometry') != layout):
        raise ValueError('GLA-CLIP input, vocabulary, recipe or window grid mismatch')
    value = _prepare(rgb, layout)
    if (value.dtype != np.float32 or value.shape != (1, 3, *layout['resized_hw'])
            or not value.flags.c_contiguous):
        raise ValueError('GLA-CLIP requires a contiguous float32 NCHW input')
    expected = hash_array(value)
    received = meta.get('model_input_sha256')
    if received != expected:
        raise ValueError(
            f'GLA-CLIP model_input_sha256 mismatch (expected {expected}, got {received}). '
            'Check OpenCV and NumPy versions, RGB resize and normalization in both '
            'the comparison and worker environments.')
    winner, ties = _winners(native['scores'], vocabulary)
    extra = native.get('extra_arrays', {})
    if (set(extra) != {'winner'} or extra['winner'].dtype != np.int32
            or not np.array_equal(extra['winner'], winner) or meta.get('tie_pixels') != ties):
        raise ValueError('GLA-CLIP winner or tie count mismatch')
