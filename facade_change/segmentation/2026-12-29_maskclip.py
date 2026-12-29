"""Fit the actual MaskCLIP visual projection once, then reuse it with or without LP."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.real_eval import semantic_adapters as adapters
from scripts.real_eval.semantic_config import _vocabularies

from ..io import read_json, sha256
from ..methods.dinov2 import _source_provenance
from . import HEAD_DESCRIPTIONS, model_recipe, saved_recipe


def training_inputs(categories, methods_config, source_root, checkpoint):
    """Resolve the same local CLIP and prompts as S1, without loading DINO or the graph."""
    manifest = {}
    hashes = {}
    if methods_config:
        path = Path(methods_config).expanduser().resolve()
        hashes[str(path)] = sha256(path)
        manifest = read_json(path)
    stock = manifest.get("segmenters", {}).get("lposs_stock", {})
    spec = {k: stock[k] for k in ("model_config", "cache_home") if k in stock}
    spec.update(kind="stock_maskclip", source_root=source_root or stock.get("source_root"),
                clip_checkpoint=checkpoint or stock.get("clip_checkpoint", "auto"))
    if not spec["source_root"]:
        raise ValueError("MaskCLIP needs --methods-config with segmenters.lposs_stock or --source-root")
    checked = adapters.preflight(spec)
    if not checked["ok"]:
        raise ValueError("MaskCLIP: " + ", ".join(checked["errors"]))
    vocab = manifest.get("vocabularies", {}).get("domain")
    if vocab is None:
        vocab = _vocabularies(categories, None)[0]
    vocab = adapters._vocabulary(vocab)
    if [v["name"] for v in vocab] != [c["name"] for c in categories]:
        raise ValueError("MaskCLIP domain vocabulary must match the current ontology in channel order")
    cfg = checked["config"]
    details = dict(vocabulary=vocab, model_config=cfg["model_config"],
                   model_config_sha256=checked["files"]["model_config"]["sha256"])
    return cfg["source_root"], cfg["clip_checkpoint"], hashes, details


def projection(saved, expected):
    state = saved.get("head_state_dict")
    if (saved_recipe(saved["config"]) != model_recipe("maskclip_ft")
            or saved.get("kind") != "maskclip_semantic" or saved.get("lora_state_dict") != {}
            or "adapter_state_dict" in saved or not isinstance(state, dict) or set(state) != {"weight"}):
        raise ValueError("Expected the trained MaskCLIP visual projection")
    weight = state["weight"]
    if (not isinstance(weight, torch.Tensor) or weight.shape != expected.shape
            or weight.dtype != expected.dtype or not torch.isfinite(weight).all()):
        raise ValueError("Invalid MaskCLIP projection shape, dtype or values")
    return weight


class MaskClipProjection(nn.Module):
    def __init__(self, stock):
        super().__init__()
        self.architecture = model_recipe("maskclip_ft")
        self.encoder = stock.model.requires_grad_(False)
        self.register_buffer("text", stock.prototypes.prototypes.detach().float(), persistent=False)
        visual = self.encoder.clip.visual
        weight = visual.proj.detach().float()
        if weight.ndim != 2 or weight.shape[1] != self.text.shape[1]:
            raise ValueError("Incompatible CLIP visual projection or prompt dimension")
        self.head = nn.Linear(*weight.shape, bias=False, device=weight.device)
        with torch.no_grad():
            self.head.weight.copy_(weight.T)
        # Stock clip_dense is no_grad. Let it return the patch features immediately
        # before the projection, then differentiate the original matrix outside it.
        visual.proj = nn.Parameter(torch.eye(weight.size(0), device=weight.device), requires_grad=False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def checkpoint_layers(self):
        return {"head": self.head}

    def restore_layers(self, saved):
        weight = projection(saved, self.head.weight)
        self.head.load_state_dict({"weight": weight}, strict=True)

    def forward(self, rgb):
        patches = self.encoder.clip_dense(rgb)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            features = self.head(patches.float().movedim(1, -1))
            cosine = F.normalize(features, dim=-1) @ F.normalize(self.text, dim=-1).T
            logits = cosine.movedim(-1, 1) * self.architecture["cosine_scale"]
            return F.interpolate(logits, rgb.shape[-2:], mode="bilinear", align_corners=False)


def load_model(config, device):
    cfg = config["maskclip"]
    if sha256(cfg["model_config"]) != cfg["model_config_sha256"]:
        raise ValueError("MaskCLIP model settings changed since preparation")
    stock = adapters.make_segmenter(
        dict(kind="stock_maskclip", source_root=config["source_root"], device=str(device),
             clip_checkpoint=config["checkpoint"], model_config=cfg["model_config"]),
        cfg["vocabulary"])
    recipe = saved_recipe(config)
    if (stock.model.patch_size != recipe["patch_size"] or stock.model.clip.visual.proj is None
            or stock.class_names != [c["name"] for c in config["categories"]]):
        raise ValueError("Expected OpenCLIP ViT-B/16 with a visual projection")
    model = MaskClipProjection(stock)
    return model, dict(
        backbone="maskclip_vitb16", backbone_frozen=not any(p.requires_grad for p in model.encoder.parameters()),
        trainable="visual.proj", trainable_tensor="head.weight",
        architecture=recipe, head=HEAD_DESCRIPTIONS["maskclip_ft"],
        sources=_source_provenance(config["source_root"]),
        checkpoint=stock.metadata["provenance"]["files"]["clip_checkpoint"],
        num_classes=len(config["categories"]), device=str(device),
        prediction="independent sigmoid >= 0.5 on 100 * cosine", graph=False, downloads=False)
