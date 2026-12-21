"""Pinned THU-MIG YOLOE text and visual detector. No framework imports at module load."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .robustness_common import digest
from .semantic_cache import hash_array


REVISION = '40cd606cabdbe2b566d6f14a6b162c89206e9a1b'
CALLABLE = 'ultralytics.YOLOE.get_text_pe/set_classes/predict'
VISUAL_CALLABLE = 'ultralytics.YOLOE.get_visual_pe/set_classes/predict'
PREPROCESS = 'RGB CHW float32 /255, centered 640 linear, mask uint8 0/1 pad 0, nearest 1/8'
REDUCER = 'equal image mean per class then L2 normalization'
MOBILE = 'third_party/ml-mobileclip'
PREDICT = dict(imgsz=640, conf=0.0, iou=.7, max_det=300, agnostic_nms=False,
               retina_masks=False, verbose=False, save=False)


def queries(vocabulary, channels=None):
    # A detector channel is a prompt, not an ontology bit or category ID.
    if channels is not None:
        if (not isinstance(channels, list) or not channels
                or any(type(i) is not int or not 0 <= i < len(vocabulary) for i in channels)
                or channels != sorted(set(channels))):
            raise ValueError('Expected ordered distinct visual channels')
        return [f'object{i}' for i in range(len(channels))], channels
    pairs = [(text, i) for i, row in enumerate(vocabulary) for text in row['prompts']]
    texts = [p[0] for p in pairs]
    if not texts or len(set(texts)) != len(texts):
        raise ValueError('YOLOE requires distinct ordered prompts')
    return texts, [p[1] for p in pairs]


def _check_installation(root, files):
    from .semantic_adapters import _file_info

    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(root), *args],
                                           stderr=subprocess.PIPE, text=True).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError(f'Cannot verify YOLOE checkout: {error.stderr.strip()}') from error

    if (git('rev-parse', 'HEAD') != REVISION
            or git('status', '--porcelain', '--', 'ultralytics', MOBILE + '/mobileclip')):
        raise ValueError(f'Expected clean THU-MIG/yoloe sources at {REVISION}')
    for name in ('torch', 'torchvision', 'clip', 'timm', 'open_clip'):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise ImportError(f'Missing local YOLOE dependency: {name}')
        if name == 'open_clip':
            package = Path(spec.origin).parent
            files['tokenizer'] = _file_info(package / 'tokenizer.py')
            files['bpe'] = _file_info(package / 'bpe_simple_vocab_16e6.txt.gz')


def resources(checked):
    """Resolve the actual local text-model convention without importing YOLOE."""
    from .semantic_adapters import _file_info, _source_info

    cfg, files = checked['config'], checked['files']
    for key in ('source_root', 'checkpoint', 'text_checkpoint'):
        path = Path(cfg[key]).expanduser()
        if not path.is_absolute():
            raise ValueError(f'YOLOE requires an absolute local {key}')
        cfg[key] = str(path.resolve(strict=True))
    root = Path(cfg['source_root'])
    if (not cfg['checkpoint'].endswith('.pt')
            or Path(cfg['text_checkpoint']).name != 'mobileclip_blt.pt'):
        raise ValueError('Expected a local YOLOE .pt and mobileclip_blt.pt')
    files.update(detector=_file_info(__file__), checkpoint=_file_info(cfg['checkpoint']),
                 text_checkpoint=_file_info(cfg['text_checkpoint']),
                 defaults=_file_info(root / 'ultralytics/cfg/default.yaml'),
                 text_config=_file_info(root / MOBILE / 'mobileclip/configs/mobileclip_b.json'))
    _check_installation(root, files)
    source = _source_info(root, ['ultralytics', MOBILE + '/mobileclip'])
    checked['sources']['yoloe'] = dict(source, revision=REVISION, callable=CALLABLE)


def transform(shape):
    """LetterBox(auto=False) and the inverse already applied by SegmentationPredictor."""
    h, w = shape
    side = PREDICT['imgsz']
    gain = min(side / h, side / w)
    rh, rw = round(h * gain), round(w * gain)
    if min(rh, rw) < 1:
        raise ValueError('YOLOE letterbox has an empty axis')
    return dict(source_hw=[h, w], detector_hw=[side, side], resized_hw=[rh, rw],
                pad_ltrb=[(side - rw) // 2, (side - rh) // 2,
                          (side - rw + 1) // 2, (side - rh + 1) // 2],
                gain=gain, scale_boxes_pad_xy=[round((side - n * gain) / 2 - .1)
                                                for n in (w, h)],
                inverse='ultralytics.utils.ops.scale_boxes', boxes='native_xyxy',
                detector_masks='letterbox_hw')


def visual_inputs(rgb, mask):
    """Mirror predict_vp.process_mask_label and LoadVisualPrompt of the pinned revision."""
    import cv2

    if mask.dtype != bool or mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError('Expected a nonempty native support mask')
    layout = transform(mask.shape)
    h, w = layout['resized_hw']
    left, top, right, bottom = layout['pad_ltrb']

    def pad(array, value):
        scaled = cv2.resize(array, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(scaled, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                  value=value)

    pixels = pad(rgb, (114, 114, 114))
    # Padding the mask with zero directly avoids confusing image padding with positives.
    prompt = pad(mask.astype(np.uint8), 0)[::8, ::8]
    if not prompt.any():
        raise ValueError('Support disappears on the YOLOE prompt grid')
    image = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return image, prompt[None, None].astype(np.float32)


def reduce_visual(vectors):
    values = np.asarray(vectors, dtype=np.float64)
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or np.any(np.linalg.norm(values, axis=1) == 0)):
        raise ValueError('Expected nonzero finite per-image visual embeddings')
    mean = values.mean(axis=0)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Invalid visual mean norm')
    return (mean / norm).astype(np.float32)


def _load(config):
    """Only called in the isolated detector process, with fingerprinted local files."""
    root = Path(config['source_root'])
    sys.path[:0] = [str(root), str(root / MOBILE)]
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', HF_HUB_OFFLINE='1')
    import ultralytics
    import mobileclip
    from ultralytics.utils import downloads

    for module, folder in ((ultralytics, root), (mobileclip, root / MOBILE)):
        expected = folder / module.__name__ / '__init__.py'
        if Path(module.__file__).resolve() != expected.resolve():
            raise ImportError(f'Unexpected {module.__name__} package location')

    # This revision calls attempt_download_asset even for local model paths.
    def local_only(file, **kwargs):
        path = Path(file).resolve(strict=True)
        if str(path) != config['checkpoint']:
            raise ValueError('Only the checked YOLOE checkpoint is allowed')
        return str(path)

    downloads.attempt_download_asset = local_only
    return ultralytics.YOLOE(config['checkpoint'])


class Detector:
    def __init__(self, config, vocabulary):
        self.temp = tempfile.TemporaryDirectory(prefix='facade-yoloe-')
        os.environ['YOLO_CONFIG_DIR'] = self.temp.name
        self.texts, _ = queries(vocabulary)
        self.vocabulary = vocabulary
        self.text_checkpoint = config['text_checkpoint']
        self.device = config['device']
        self.config = config
        self._reset()
        if not config.get('s1_visual'):
            self._text()
        self.metadata = dict(revision=REVISION, callable=CALLABLE, prompts=self.texts,
                             vocabulary_sha256=digest(vocabulary), predict=PREDICT,
                             downloads=False)
        if config.get('s1_visual'):
            self.metadata.update(callable=VISUAL_CALLABLE, prompts=[])

    def _reset(self):
        # A predictor may have fused installed class vectors into the YOLOE head.
        self.condition = None
        self.model = None
        self.model = _load(self.config)
        self.model.predictor = None
        self.model.to(self.device)
        if (self.model.task != 'segment'
                or self.model.model.args.get('text_model') != 'mobileclip:blt'):
            raise ValueError('Expected text-prompted YOLOE segmentation with mobileclip:blt')

    def _text(self):
        from .semantic_adapters import _cwd

        if self.condition == 'text':
            return
        if self.condition is not None:
            self._reset()
        with _cwd(Path(self.text_checkpoint).parent):
            self.model.set_classes(self.texts, self.model.get_text_pe(self.texts))
        self.condition = 'text'

    def encode_visual(self, rgb, mask):
        from .semantic_adapters import _numpy

        image, prompt = visual_inputs(rgb, mask)
        if self.condition is not None:
            self._reset()
        value = _numpy(_visual_pe(self.model, self.device, image, prompt))
        if value.ndim != 3 or value.shape[:2] != (1, 1):
            raise ValueError('Expected one YOLOE embedding [1,1,D]')
        reduce_visual(value[0])
        return dict(vector=value[0, 0]), dict(
            callable=VISUAL_CALLABLE, rgb_sha256=hash_array(rgb), mask_sha256=hash_array(mask),
            image_tensor_sha256=hash_array(image), prompt_tensor_sha256=hash_array(prompt),
            transform=transform(mask.shape), preprocessing=PREPROCESS)

    def detect_visual(self, rgb, embeddings, channels):
        names, _ = queries(self.vocabulary, channels)
        if (embeddings.dtype != np.float32 or embeddings.ndim != 3
                or embeddings.shape[:2] != (1, len(names))
                or not np.allclose(np.linalg.norm(embeddings, axis=2), 1, atol=1e-6)):
            raise ValueError('Expected normalized visual classes [1,C,D]')
        if self.condition is not None:
            self._reset()
        self.condition = 'visual'
        self.model.set_classes(names, _class_tensor(embeddings, self.device))
        arrays, details = self._predict(rgb, names)
        details.update(callable=VISUAL_CALLABLE, prompts=names, visual_channels=channels,
                       embeddings_sha256=hash_array(embeddings))
        return arrays, details

    def detect_boxes(self, rgb):
        self._text()
        return self._predict(rgb, self.texts)

    def _predict(self, rgb, expected):
        from PIL import Image
        from .semantic_adapters import _numpy

        result, = self.model.predict(Image.fromarray(rgb), device=self.device, **PREDICT)
        shape = rgb.shape[:2]
        names = result.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        if names != dict(enumerate(expected)):
            raise ValueError('YOLOE returned unknown or reordered classes')
        if (tuple(result.orig_shape) != shape or tuple(result.boxes.orig_shape) != shape
                or result.orig_img.dtype != rgb.dtype
                or not np.array_equal(result.orig_img, rgb[..., ::-1])
                or list(self.model.predictor.imgsz) != transform(shape)['detector_hw']):
            raise ValueError('Untraceable YOLOE source RGB or letterbox geometry')
        arrays = dict(detections=_numpy(result.boxes.data))
        if result.masks is not None:
            masks = _numpy(result.masks.data)
            if not ((masks == 0) | (masks == 1)).all():
                raise ValueError('Malformed YOLOE instance masks')
            arrays['detector_masks'] = masks.astype(bool)
        return arrays, dict(rgb_sha256=hash_array(rgb), transform=transform(shape))

    def close(self):
        self.model = None
        self.temp.cleanup()


def _class_tensor(array, device):
    import torch

    return torch.from_numpy(array).to(device)


def _visual_pe(model, device, image, prompt):
    import torch

    model.model.eval()
    with torch.inference_mode():
        return model.get_visual_pe(_class_tensor(image, device),
                                   visual=_class_tensor(prompt, device))


def validate(arrays, metadata, rgb, vocabulary, channels=None):
    texts, _ = queries(vocabulary, channels)
    expected = CALLABLE if channels is None else VISUAL_CALLABLE
    if (metadata.get('rgb_sha256') != hash_array(rgb)
            or metadata.get('transform') != transform(rgb.shape[:2])):
        raise ValueError('Stale YOLOE RGB or transform mismatch')
    if (metadata.get('prompts') != texts or metadata.get('vocabulary_sha256') != digest(vocabulary)
            or metadata.get('revision') != REVISION or metadata.get('callable') != expected
            or metadata.get('visual_channels') != channels
            or metadata.get('predict') != PREDICT):
        raise ValueError('YOLOE vocabulary or implementation mismatch')
    data = arrays.get('detections')
    if (set(arrays) - {'detections', 'detector_masks'} or not isinstance(data, np.ndarray)
            or data.dtype.kind != 'f' or data.ndim != 2 or data.shape[1] != 6
            or len(data) > PREDICT['max_det'] or not np.isfinite(data).all()):
        raise ValueError('Expected finite N x 6 YOLOE detections')
    x0, y0, x1, y1, score, label = data.T
    h, w = rgb.shape[:2]
    if not ((0 <= x0) & (x0 < x1) & (x1 <= w) & (0 <= y0) & (y0 < y1) & (y1 <= h)).all():
        raise ValueError('Invalid native YOLOE XYXY bounds')
    if not ((0 <= label) & (label < len(texts)) & (np.floor(label) == label)).all():
        raise ValueError('Unknown YOLOE output class')
    if not ((0 <= score) & (score <= 1)).all():
        raise ValueError('Invalid YOLOE confidence')
    if 'detector_masks' in arrays:
        masks = arrays['detector_masks']
        if masks.dtype != bool or masks.shape != (len(data), *metadata['transform']['detector_hw']):
            raise ValueError('YOLOE detector mask grid mismatch')
    return data


def select(data, shape, head, vocabulary, confidence, cap, channels=None):
    """Project vocabulary indices onto prepared IDs without using evaluation inputs."""
    texts, channels = queries(vocabulary, channels)
    raw, boxes, classes = [], [], []
    threshold = data.dtype.type(confidence)
    all_boxes = np.zeros((len(head), *shape), bool)
    selected = np.zeros_like(all_boxes)
    for index, (x0, y0, x1, y1, score, label) in enumerate(data.tolist()):
        prompt = int(label)
        channel = channels[prompt]
        row = head[channel]
        coords = [int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))]
        left, top, right, bottom = coords
        all_boxes[channel, top:bottom, left:right] = True
        raw.append(dict(index=index, native_xyxy=[x0, y0, x1, y1], xyxy=coords,
                        score=score, prompt_index=prompt, prompt=texts[prompt],
                        class_id=row['category_id'], name=row['name'], channel=channel,
                        discarded='below_threshold' if score < threshold else None))
    for row in head:
        candidates = [r for r in raw if r['channel'] == row['channel']]
        eligible = sorted(
            (r for r in candidates if not r['discarded']),
            key=lambda r: (-r['score'], r['native_xyxy'], r['prompt_index'], r['index']))
        for item in eligible[cap:]:
            item['discarded'] = 'proposal_cap'
        for item in eligible[:cap]:
            item['proposal_index'] = len(boxes)
            boxes.append({k: item[k] for k in ('channel', 'name', 'xyxy')})
            left, top, right, bottom = item['xyxy']
            selected[row['channel'], top:bottom, left:right] = True
        classes.append(dict(class_id=row['category_id'], name=row['name'],
                            candidates=len(candidates), selected=min(len(eligible), cap),
                            discarded=dict(below_threshold=len(candidates) - len(eligible),
                                           proposal_cap=max(0, len(eligible) - cap))))
    return raw, boxes, classes, dict(all_detection_union=all_boxes, box_union=selected)
