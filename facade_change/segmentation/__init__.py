"""Supervised facade segmentation, separate from temporal change detection."""


# Keep the recipe readable by the CPU preflight without importing torch.
HEAD_DESCRIPTIONS = {
    "linear": "BatchNorm2d + Conv2d(kernel_size=1)",
    "cnn": "Conv2d(1x1) + Conv2d(3x3) + GELU + Conv2d(1x1)",
}


def model_recipe(head="linear", lora_rank=0):
    if not isinstance(head, str) or head not in HEAD_DESCRIPTIONS:
        raise ValueError("Expected a linear or cnn segmentation head")
    if type(lora_rank) is not int or lora_rank < 0:
        raise ValueError("--lora-rank must be a non-negative integer")
    if lora_rank and head != "linear":
        raise ValueError("LoRA requires --head linear")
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
        raise ValueError("Invalid DINO segmentation architecture")
    return saved
