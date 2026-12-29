"""GeSCF on registered crop pairs, using the authors' SAM variant and native mask."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .base import file_provenance, mask_scores, validate_rgb_inputs
from .dinov2 import _assert_package_source, _checkpoint, _freeze


def _framework(folder):
    # The upstream predictor uses both spellings for its bundled SAM package.
    # cd-all starts this adapter in a dedicated Python process.
    src = Path(folder) / "src"
    sam = src / "segment_anything_model"
    for module in ("utils", "registration", "pseudo_generator", "framework", "segment_anything_model"):
        _assert_package_source(module, src)
    sys.path.insert(0, str(src))
    try:
        if "segment_anything_model" not in sys.modules:
            spec = importlib.util.spec_from_file_location("segment_anything_model", sam / "__init__.py")
            package = importlib.util.module_from_spec(spec)
            sys.modules["segment_anything_model"] = package
            sys.modules.setdefault("segment_anything", package)
            spec.loader.exec_module(package)
        return importlib.import_module("framework")
    finally:
        sys.path.pop(0)


class GeSCF:
    def __init__(self, settings):
        assets = importlib.import_module("..2026-12-29_cd_extensions", __package__)
        assets.verify(settings)
        self.device = torch.device(settings["device"])
        if self.device.type != "cuda":
            raise ValueError("The GeSCF implementation requires CUDA")
        self.framework = _framework(settings["source_root"])
        registry = sys.modules["segment_anything_model"].sam_model_registry
        sam = registry["vit_h"](checkpoint=None)
        sam.load_state_dict(_checkpoint(settings["checkpoint_path"])[0], strict=True)
        _freeze(sam, self.device)
        args = SimpleNamespace(test_dataset="Random", output_size=224, feature_facet="key",
                               feature_layer=17, embedding_layer=32, sam_backbone="vit_h",
                               pseudo_backbone="vit_h", points_per_side=32, pred_iou_thresh=.7,
                               stability_score_thresh=.7)

        class Aligned(self.framework.GeSCF):
            def load_img(self, rgb):
                image = cv2.resize(rgb, self.img_size, interpolation=cv2.INTER_LINEAR)
                return image, None, self.transform()(image).unsqueeze(0)

        original = self.framework.load_backbones
        try:
            self.framework.load_backbones = lambda *_: (sam, sam)
            self.model = Aligned(args).eval()
        finally:
            self.framework.load_backbones = original
        # Only the SAM work batch changes. The point grid and acceptance tests stay fixed.
        self.model.automatic_mask_generator.points_per_batch = 16
        self.metadata = dict(
            method="gescf", output_kind="native_mask", device=str(self.device),
            implementation_version="gescf-aligned-v1", source=settings["code"],
            checkpoint=file_provenance(settings["checkpoint_path"]), author_settings=vars(args),
            settings=dict(alignment="external common anchor only, coarse_transform disabled",
                          output_grid="native binary mask on anchor grid 224x224, no inverse warp", points_per_batch=16, padding="common grey"))
        self.native_prediction = None

    @torch.inference_mode()
    def __call__(self, reference, source, support):
        validate_rgb_inputs(reference, source, support)
        if support.shape != (224, 224):
            raise ValueError("GeSCF adapter expects the 224x224 CD grid")
        first, last = (np.where(support[:, :, None], rgb, np.uint8(127)) for rgb in (reference, source))
        original = self.framework.coarse_transform
        try:
            # The input pair is already warped into the anchor frame. No second SuperPoint warp.
            self.framework.coarse_transform = lambda *args: (args[3], None, False)
            with torch.cuda.device(self.device):
                mask = self.model(first, last)
        finally:
            self.framework.coarse_transform = original
        if mask.shape != support.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("Invalid GeSCF native mask")
        self.native_prediction = mask.astype(bool) & support
        return mask_scores(self.native_prediction, support)
