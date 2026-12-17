"""Pinned THU-MIG YOLOE text detector. Imported without model frameworks."""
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
MOBILE = 'third_party/ml-mobileclip'
PREDICT = dict(imgsz=640, conf=0.0, iou=.7, max_det=300, agnostic_nms=False,
               retina_masks=False, verbose=False, save=False)


def queries(vocabulary):
    # A detector channel is a prompt, not an ontology bit or category ID.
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
        from .semantic_adapters import _cwd

        self.temp = tempfile.TemporaryDirectory(prefix='facade-yoloe-')
        os.environ['YOLO_CONFIG_DIR'] = self.temp.name
        self.texts, _ = queries(vocabulary)
        self.device = config['device']
        self.model = _load(config)
        self.model.to(self.device)
        if (self.model.task != 'segment'
                or self.model.model.args.get('text_model') != 'mobileclip:blt'):
            raise ValueError('Expected text-prompted YOLOE segmentation with mobileclip:blt')
        # nn/text_model.py opens mobileclip_blt.pt relative to the current directory.
        with _cwd(Path(config['text_checkpoint']).parent):
            self.model.set_classes(self.texts, self.model.get_text_pe(self.texts))
        self.metadata = dict(revision=REVISION, callable=CALLABLE, prompts=self.texts,
                             vocabulary_sha256=digest(vocabulary), predict=PREDICT, downloads=False)

    def detect_boxes(self, rgb):
        from PIL import Image
        from .semantic_adapters import _numpy

        result, = self.model.predict(Image.fromarray(rgb), device=self.device, **PREDICT)
        shape = rgb.shape[:2]
        names = result.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        if names != dict(enumerate(self.texts)):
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


def validate(arrays, metadata, rgb, vocabulary):
    texts, _ = queries(vocabulary)
    if (metadata.get('rgb_sha256') != hash_array(rgb)
            or metadata.get('transform') != transform(rgb.shape[:2])):
        raise ValueError('Stale YOLOE RGB or transform mismatch')
    if (metadata.get('prompts') != texts or metadata.get('vocabulary_sha256') != digest(vocabulary)
            or metadata.get('revision') != REVISION or metadata.get('callable') != CALLABLE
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


def select(data, shape, head, vocabulary, confidence, cap):
    """Project vocabulary indices onto prepared IDs without using evaluation inputs."""
    texts, channels = queries(vocabulary)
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
