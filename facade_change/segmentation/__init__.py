"""Supervised facade segmentation, separate from temporal change detection."""
import hashlib
import io
import sys
from pathlib import Path


CLIP_HEADS = ("maskclip_ft", "maskclip_ft_depth1")

# Keep the recipe readable by the CPU preflight without importing torch.
HEAD_DESCRIPTIONS = {
    "linear": "BatchNorm2d + Conv2d(kernel_size=1)",
    "linear_last": "Last block + BatchNorm2d + Conv2d(kernel_size=1)",
    "linear_spaced": "Blocks 3,6,9,12 + BatchNorm2d + Conv2d(kernel_size=1)",
    "cnn": "Conv2d(1x1) + Conv2d(3x3) + GELU + Conv2d(1x1)",
    "set": "SET amplitude/phase tokens + linear probe",
    "spatial": "Matched spatial tokens + linear probe",
    "set_m2f": "SET amplitude/phase tokens + class-query Mask2Former",
    "spatial_m2f": "Matched spatial tokens + class-query Mask2Former",
    "maskclip_ft_depth1": "MaskCLIP visual projection and final ViT value path",
    "maskclip_ft": "MaskCLIP visual projection fine-tuning with fixed text prototypes",
}


def mask2former_cache():
    root = Path.home() / ".cache/facade-change/2026-12-29-mask2former-4.46.3"
    return root / f"py{sys.version_info.major}{sys.version_info.minor}"


def feature_description(recipe):
    if "feature_blocks" in recipe:
        return "normalized_patch_maps_zero_based_" + "_".join(map(str, recipe["feature_blocks"]))
    return "last_four_normalized_intermediate_patch_maps"


def model_recipe(head="linear", lora_rank=0):
    if not isinstance(head, str) or head not in HEAD_DESCRIPTIONS:
        raise ValueError(f"Expected one of {tuple(HEAD_DESCRIPTIONS)}")
    if type(lora_rank) is not int or lora_rank < 0:
        raise ValueError("--lora-rank must be a non-negative integer")
    if lora_rank and head != "linear":
        raise ValueError("LoRA requires --head linear")
    if head == "maskclip_ft_depth1":
        return dict(head=head, lora_rank=0, encoder="ViT-B-16", trainable="visual.proj + final value path",
                    depth=1, cosine_scale=100.0, patch_size=16)
    if head == "maskclip_ft":
        return dict(head=head, lora_rank=0, encoder="ViT-B-16", trainable="visual.proj",
                    cosine_scale=100.0, patch_size=16)
    if head in ("linear_last", "linear_spaced"):
        return dict(head=head, lora_rank=0, decoder="linear",
                    feature_blocks=[11] if head == "linear_last" else [2, 5, 8, 11])
    if head in ("set", "spatial", "set_m2f", "spatial_m2f"):
        cfg = dict(head=head, lora_rank=0, blocks="all", branches=2, tokens=32,
                   hidden=64, decoder="linear", attention="first_branch_eval_per_image_per_token",
                   transform="fft2_amp_phase_ifft2_real" if head.startswith("set") else "spatial_mean")
        if head.endswith("_m2f"):
            cfg.update(decoder="mask2former", transformers="4.46.3", feature_strides=[4, 8, 16, 32],
                       encoder_layers=6, decoder_layers=10, query_order="one per COCO channel",
                       width=256, heads=8, dropout=0.0)
        return cfg
    return {"head": head, "cnn_width": 64 if head == "cnn" else None,
            "lora_rank": lora_rank, "lora_scale": 1.0 if lora_rank else 0.0,
            "lora_blocks": [-4, -3, -2, -1] if lora_rank else [],
            "lora_projections": ["q", "v"] if lora_rank else []}


def saved_recipe(config):
    if "architecture" not in config:  # Original v1 linear probe.
        return model_recipe()
    saved = config["architecture"]
    if (not isinstance(saved, dict)
            or saved != model_recipe(saved.get("head"), saved.get("lora_rank"))):
        raise ValueError("Invalid segmentation architecture")
    return saved


def checkpoint_snapshot(path, expected_sha256):
    """Bind the restricted loader's input and its provenance to a single read."""
    path = path.resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Training artifact hash mismatch: best.pth ({path}), "
                         f"expected {expected_sha256}, got {digest}")
    return io.BytesIO(data), dict(path=str(path), size_bytes=len(data), sha256=digest)
