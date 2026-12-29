"""DINOv2 patch hierarchy with the Transformers Mask2Former pixel and query decoders."""
from __future__ import annotations

import sys

import torch
from torch.nn import functional as F

from . import mask2former_cache

cache = mask2former_cache()
if cache.is_dir():
    sys.path.insert(0, str(cache))
try:
    import transformers
    from transformers.models.mask2former.modeling_mask2former import (
        Mask2FormerConfig, Mask2FormerPixelDecoder, Mask2FormerPreTrainedModel,
        Mask2FormerTransformerModule,
    )
except (ImportError, RuntimeError) as exc:
    raise ImportError(f"Run seg-all --smoke --setup-mask2former in the DINO environment · {exc}") from exc


class ClassMaskDecoder(Mask2FormerPreTrainedModel):
    """One mask query per ordered class. Overlapping classes use independent BCE + Dice."""

    def __init__(self, recipe, channels, classes):
        if transformers.__version__ != recipe["transformers"]:
            raise ValueError(f"Expected transformers {recipe['transformers']}, got {transformers.__version__}. "
                             "Use seg-all --smoke --setup-mask2former")
        cfg = Mask2FormerConfig(
            num_queries=classes, num_labels=classes, feature_strides=recipe["feature_strides"],
            feature_size=recipe["width"], hidden_dim=recipe["width"], mask_feature_size=recipe["width"],
            encoder_layers=recipe["encoder_layers"], decoder_layers=recipe["decoder_layers"],
            num_attention_heads=recipe["heads"], dropout=recipe["dropout"], use_auxiliary_loss=False,
        )
        super().__init__(cfg)
        self.pixel_decoder = Mask2FormerPixelDecoder(cfg, [channels] * 4)
        self.transformer = Mask2FormerTransformerModule(cfg.feature_size, cfg)
        self.post_init()

    def forward(self, features, padded_shape):
        # ViT has one patch grid. Resample before deformable attention and the FPN.
        with torch.autocast(device_type=features[0].device.type, enabled=False):
            pyramid = []
            for x, stride in zip(features, self.config.feature_strides):
                shape = [(s + stride - 1) // stride for s in padded_shape]
                pyramid.append(F.interpolate(x.float(), size=shape, mode="bilinear", align_corners=False))
            pixels = self.pixel_decoder(pyramid)
            queries = self.transformer(pixels.multi_scale_features, pixels.mask_features)
            return queries.masks_queries_logits[-1]
