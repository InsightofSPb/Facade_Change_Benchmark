"""Supervised facade segmentation, separate from temporal change detection."""
import hashlib
import io


# Keep the recipe readable by the CPU preflight without importing torch.
HEAD_DESCRIPTIONS = {
    "linear": "BatchNorm2d + Conv2d(kernel_size=1)",
    "cnn": "Conv2d(1x1) + Conv2d(3x3) + GELU + Conv2d(1x1)",
    "set": "SET amplitude/phase tokens + linear probe",
    "spatial": "Matched spatial tokens + linear probe",
    "maskclip_ft": "MaskCLIP visual projection fine-tuning with fixed text prototypes",
}


def model_recipe(head="linear", lora_rank=0):
    if not isinstance(head, str) or head not in HEAD_DESCRIPTIONS:
        raise ValueError(f"Expected one of {tuple(HEAD_DESCRIPTIONS)}")
    if type(lora_rank) is not int or lora_rank < 0:
        raise ValueError("--lora-rank must be a non-negative integer")
    if lora_rank and head != "linear":
        raise ValueError("LoRA requires --head linear")
    if head == "maskclip_ft":
        return dict(head=head, lora_rank=0, encoder="ViT-B-16", trainable="visual.proj",
                    cosine_scale=100.0, patch_size=16)
    if head in ("set", "spatial"):
        return dict(head=head, lora_rank=0, blocks="all", branches=2, tokens=32,
                    hidden=64, decoder="linear", attention="first_branch_eval_per_image_per_token",
                    transform="fft2_amp_phase_ifft2_real" if head == "set" else "spatial_mean")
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
