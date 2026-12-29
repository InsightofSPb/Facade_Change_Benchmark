"""DINOv2 with a supervised multi-label head and optional Q/V adaptation.

The default head uses the ordinary BatchNorm + 1x1 classifier pattern of DINOv2's
linear segmentation probes, without importing the legacy mmseg dependency.
This is a project baseline, not a reproduction of the author's training recipe:
we use single-device BatchNorm, overlapping COCO labels and masked BCE + Dice.
"""
from __future__ import annotations

import importlib

import torch
from torch import nn
from torch.nn import functional as F

from . import CLIP_HEADS, HEAD_DESCRIPTIONS, feature_description, model_recipe, saved_recipe


class _LoRAQKV(nn.Module):
    """Keep one frozen fused projection and add independent updates to Q and V."""

    def __init__(self, base, width, rank, scale):
        super().__init__()
        if (not isinstance(base, nn.Linear) or base.in_features != width
                or base.out_features != 3 * width):
            raise ValueError("LoRA requires a fused DINO attention qkv of shape (3D, D)")
        self.base = base
        self.scale = scale
        self.adapters = nn.ModuleDict()
        for name in ("q", "v"):
            a = nn.Linear(width, rank, bias=False)
            b = nn.Linear(rank, width, bias=False)
            nn.init.zeros_(b.weight)
            self.adapters[name] = nn.Sequential(a, b)

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat((q + self.scale * self.adapters["q"](x), k,
                          v + self.scale * self.adapters["v"](x)), dim=-1)


class FrozenDinoSegmenter(nn.Module):
    """Probe concatenated patch maps while keeping pretrained weights fixed.

    Inputs are RGB floats in [0, 1] on the stored image grid. The backbone sees
    ImageNet normalization and bottom/right padding to its patch size. Logits
    are interpolated to the padded grid before that padding is removed.
    """

    def __init__(self, backbone, num_classes, intermediate_layers=4, *,
                 head="linear", lora_rank=0):
        super().__init__()
        self.architecture = model_recipe(head, lora_rank)
        if num_classes < 1 or intermediate_layers < 1:
            raise ValueError("num_classes and intermediate_layers must be positive")
        patch_size = getattr(backbone, "patch_size", None)
        if patch_size != 14:
            raise ValueError("Expected a DINOv2 backbone with patch size 14")
        if not callable(getattr(backbone, "get_intermediate_layers", None)):
            raise TypeError("Backbone must provide get_intermediate_layers")
        # Frozen probes can share a backbone. LoRA replaces projections in place,
        # and freezing an adapted backbone would disable its live adapters.
        previous_rank = getattr(backbone, "_segmentation_lora_rank", None)
        if previous_rank is not None and (previous_rank or lora_rank):
            raise ValueError("LoRA requires a fresh DINO backbone for each segmenter")
        self.backbone = backbone
        self.num_classes = int(num_classes)
        self.feature_blocks = self.architecture.get("feature_blocks")
        if self.feature_blocks and len(backbone.blocks) != 12:
            raise ValueError("Selected layer probes require a 12-block DINOv2")
        self.intermediate_layers = len(self.feature_blocks) if self.feature_blocks else int(intermediate_layers)
        self.patch_size = int(patch_size)
        self.feature_channels = int(backbone.embed_dim) * self.intermediate_layers
        self.backbone.requires_grad_(False)
        if head in CLIP_HEADS:
            raise ValueError("MaskCLIP requires a local CLIP encoder, not DINOv2")
        self.multiscale = self.architecture.get("decoder") == "mask2former"
        if self.multiscale:
            decoder = importlib.import_module(".2026-12-29_mask2former", __package__)
            self.head = decoder.ClassMaskDecoder(self.architecture, backbone.embed_dim, self.num_classes)
        elif head != "cnn":
            self.head = nn.Sequential(
                nn.BatchNorm2d(self.feature_channels),
                nn.Conv2d(self.feature_channels, self.num_classes, kernel_size=1),
            )
        else:
            width = self.architecture["cnn_width"]
            self.head = nn.Sequential(
                nn.Conv2d(self.feature_channels, width, kernel_size=1),
                nn.Conv2d(width, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, self.num_classes, kernel_size=1),
            )
        # The linear probe is initialized before consuming any RNG for LoRA.
        self.patch_adapters = None
        if self.architecture.get("blocks") == "all":
            adapted = importlib.import_module(".2026-12-29_set", __package__)
            self.patch_adapters = adapted.AdaptedBlocks(backbone, self.architecture)
        self.lora_blocks = []
        if lora_rank:
            blocks = getattr(backbone, "blocks", ())
            if (len(blocks) < 4 or getattr(backbone, "chunked_blocks", False)
                    or intermediate_layers != 4 or lora_rank > backbone.embed_dim):
                raise ValueError("LoRA needs four final unchunked blocks and rank <= embed_dim")
            self.lora_blocks = [len(blocks) + i for i in self.architecture["lora_blocks"]]
            attention = [getattr(blocks[i], "attn", None) for i in self.lora_blocks]
            # Validate all projections before replacing any part of the caller's model.
            wrappers = [_LoRAQKV(getattr(layer, "qkv", None), backbone.embed_dim,
                                 lora_rank, self.architecture["lora_scale"]) for layer in attention]
            for layer, wrapper in zip(attention, wrappers):
                layer.qkv = wrapper
        self.backbone.eval()
        self.backbone._segmentation_lora_rank = lora_rank
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def disable_set_ao(self):
        """Switch off inference-only amplitude normalization without touching the state dict."""
        if self.training or self.architecture["head"] not in ("set", "set_m2f"):
            raise ValueError("SET attention ablation requires an evaluated SET checkpoint")
        for adapter in self.patch_adapters:
            adapter.attention_optimization = False

    def checkpoint_layers(self):
        """Return only trained modules, including the head's normalization buffers."""
        layers = {"head": self.head}
        if self.patch_adapters is not None:
            layers["patch_adapters"] = self.patch_adapters
        for index in self.lora_blocks:
            layers[f"blocks.{index}.attn.qkv"] = self.backbone.blocks[index].attn.qkv.adapters
        return layers

    def restore_layers(self, saved):
        if saved_recipe(saved["config"]) != self.architecture:
            raise ValueError("Checkpoint architecture differs from model")
        layers = self.checkpoint_layers()
        states = saved.get("lora_state_dict", {})
        if not isinstance(states, dict) or set(states) != set(layers) - {"head", "patch_adapters"}:
            raise ValueError("Checkpoint LoRA blocks differ from model")
        states = dict(states, head=saved.get("head_state_dict"))
        if ("adapter_state_dict" in saved) != (self.patch_adapters is not None):
            raise ValueError("Checkpoint patch adapters differ from model")
        if self.patch_adapters is not None:
            states["patch_adapters"] = saved["adapter_state_dict"]
        for name, layer in layers.items():
            state, expected = states[name], layer.state_dict()
            if not isinstance(state, dict):
                raise ValueError(f"Missing checkpoint tensors for {name}")
            if set(state) != set(expected):
                raise ValueError(f"Checkpoint {name} tensor keys mismatch, "
                                 f"missing {sorted(expected.keys() - state.keys())}, "
                                 f"unexpected {sorted(state.keys() - expected.keys())}")
            for key, tensor in state.items():
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected[key].shape
                        or tensor.dtype != expected[key].dtype or not torch.isfinite(tensor).all()):
                    raise ValueError(f"Invalid checkpoint tensor {name}.{key}")
        for name, layer in layers.items():
            layer.load_state_dict(states[name], strict=True)

    def train(self, mode=True):
        super().train(mode)
        # Calling model.train() must not activate dropout or update any
        # normalization state in the pretrained feature extractor.
        self.backbone.eval()
        return self

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("Expected floating RGB tensor with shape B,3,H,W")
        height, width = rgb.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError("RGB dimensions must be nonzero")
        value = (rgb - self.rgb_mean) / self.rgb_std
        pad_h, pad_w = (-height) % self.patch_size, (-width) % self.patch_size
        # Reflection requires the padding to be smaller than the dimension;
        # replication also supports tiny synthetic smoke-test images.
        if pad_w:
            value = F.pad(value, (0, pad_w, 0, 0),
                          mode="reflect" if pad_w < width else "replicate")
        if pad_h:
            value = F.pad(value, (0, 0, 0, pad_h),
                          mode="reflect" if pad_h < height else "replicate")
        if self.patch_adapters is not None:
            features = self.patch_adapters(self.backbone, value, self.intermediate_layers)
        else:
            with torch.set_grad_enabled(bool(self.lora_blocks) and torch.is_grad_enabled()):
                features = self.backbone.get_intermediate_layers(
                    value, n=self.feature_blocks or self.intermediate_layers, reshape=True)
        expected_shape = (rgb.shape[0], int(self.backbone.embed_dim),
                          value.shape[-2] // self.patch_size,
                          value.shape[-1] // self.patch_size)
        if (len(features) != self.intermediate_layers
                or any(tuple(feature.shape) != expected_shape for feature in features)):
            raise RuntimeError("Unexpected DINOv2 intermediate feature maps")
        if self.multiscale:
            logits = self.head(features, value.shape[-2:])
        else:
            logits = self.head(torch.cat(features, dim=1))
        logits = F.interpolate(logits, size=value.shape[-2:], mode="bilinear",
                               align_corners=False)
        return logits[..., :height, :width]


def load_model(source_root, checkpoint_path, num_classes, device,
               trust_checkpoint=False, *, head="linear", lora_rank=0):
    """Load local author weights with the existing restricted-loading policy."""
    from ..methods.dinov2 import _load_dino

    backbone, provenance = _load_dino(source_root, checkpoint_path, trust_checkpoint)
    model = FrozenDinoSegmenter(backbone, num_classes, head=head, lora_rank=lora_rank).to(device)
    return model, {
        **provenance,
        "backbone": "dinov2_vits14",
        "backbone_frozen": True,
        "features": feature_description(model.architecture),
        "head": HEAD_DESCRIPTIONS[head],
        "architecture": model.architecture,
        "lora_block_indices": model.lora_blocks,
        "feature_channels": model.feature_channels,
        "num_classes": int(num_classes),
        "prediction": "independent sigmoid probabilities; fixed threshold 0.5",
        "loss": "0.5 masked BCE + 0.5 positive-class soft Dice",
        "input_preparation": "ImageNet normalization; bottom/right reflect padding to 14 (replicate for tiny dimensions)",
        "output_preparation": "bilinear logits to padded RGB grid, then remove padding",
        "downloads": False,
        "device": str(device),
    }


def masked_multilabel_loss(logits, targets, valid):
    """Equal-weight BCE and soft Dice on annotated, opaque, non-padded support.

    Each class is an independent channel, so intersecting annotations remain
    positive in all applicable channels. Other classes on annotated support are
    supervised as negative; pixels outside that support provide no supervision.
    Dice averages only classes with positive valid targets in the batch. BCE
    still penalizes false positives of absent classes on valid support.
    An all-invalid batch returns a graph-connected zero.
    """
    if logits.ndim != 4 or targets.shape != logits.shape:
        raise ValueError("logits and targets must share shape B,C,H,W")
    if valid.ndim == 3:
        valid = valid.unsqueeze(1)
    if tuple(valid.shape) not in ((logits.shape[0], 1, *logits.shape[-2:]), tuple(logits.shape)):
        raise ValueError("valid must have shape B,H,W, B,1,H,W or B,C,H,W")
    # Accumulate outside half precision, even when the forward pass uses AMP.
    scores = logits.float()
    truth = targets.to(device=logits.device, dtype=torch.float32)
    mask = valid.to(device=logits.device, dtype=torch.bool).expand_as(scores).float()
    valid_elements = mask.sum()
    bce = (F.binary_cross_entropy_with_logits(scores, truth, reduction="none")
           * mask).sum() / valid_elements.clamp_min(1.0)
    probabilities = scores.sigmoid() * mask
    masked_truth = truth * mask
    axes = (0, 2, 3)
    positive_count = masked_truth.sum(dim=axes)
    intersection = (probabilities * masked_truth).sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + positive_count
    per_class_dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    present = (positive_count > 0).float()
    dice = (per_class_dice_loss * present).sum() / present.sum().clamp_min(1.0)
    return 0.5 * bce + 0.5 * dice
