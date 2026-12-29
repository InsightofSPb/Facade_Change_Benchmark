"""Fit each MaskCLIP depth once, then reuse the selected weights with or without LP."""
import hashlib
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


class LastValueBlock(nn.Module):
    """Train just the path used by StockFeatureModel._extract_value, without Q/K decay."""

    def __init__(self, block):
        super().__init__()
        self.ln_1, self.ln_2 = block.ln_1, block.ln_2
        self.out_proj, self.mlp = block.attn.out_proj, block.mlp
        attn = block.attn
        width = attn.out_proj.in_features
        if attn.in_proj_weight.shape != (3 * width, width) or attn.in_proj_bias is None:
            raise ValueError("Expected packed QKV with bias in the last OpenCLIP block")
        # A separate leaf keeps the unused Q/K slices out of AdamW entirely.
        self.value = nn.Linear(width, width, device=attn.in_proj_weight.device)
        with torch.no_grad():
            self.value.weight.copy_(attn.in_proj_weight[-width:])
            self.value.bias.copy_(attn.in_proj_bias[-width:])

    def forward(self, tokens):
        value = tokens + self.out_proj(self.value(self.ln_1(tokens)))
        return value + self.mlp(self.ln_2(value))

    @torch.no_grad()
    def install(self, block):
        # Norms, output projection and MLP already reference this block.
        width = self.value.in_features
        block.attn.in_proj_weight[-width:].copy_(self.value.weight)
        block.attn.in_proj_bias[-width:].copy_(self.value.bias)


def projection(saved, expected, last_block=None):
    state = saved.get("head_state_dict")
    head = "maskclip_ft_depth1" if last_block is not None else "maskclip_ft"
    if (saved_recipe(saved["config"]) != model_recipe(head)
            or ("last_block_state_dict" in saved) != (last_block is not None)
            or saved.get("kind") != "maskclip_semantic" or saved.get("lora_state_dict") != {}
            or "adapter_state_dict" in saved or not isinstance(state, dict) or set(state) != {"weight"}):
        raise ValueError("Expected the trained MaskCLIP visual projection")
    weight = state["weight"]
    if (not isinstance(weight, torch.Tensor) or weight.shape != expected.shape
            or weight.dtype != expected.dtype or not torch.isfinite(weight).all()):
        raise ValueError("Invalid MaskCLIP projection shape, dtype or values")
    if last_block is not None:
        layers = saved["last_block_state_dict"]
        expected_layers = last_block.state_dict()
        if not isinstance(layers, dict) or layers.keys() != expected_layers.keys():
            raise ValueError("Missing or unexpected parameters in MaskCLIP Depth 1")
        for key, tensor in layers.items():
            ref = expected_layers[key]
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != ref.shape
                    or tensor.dtype != ref.dtype or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid Depth 1 parameter · {key}")
        last_block.load_state_dict(layers, strict=True)
    return weight


@torch.no_grad()
def restore_visual(saved, visual, head):
    """Rebuild the original packed block for both native inference paths."""
    last = visual.transformer.resblocks[-1]
    block = LastValueBlock(last) if head == "maskclip_ft_depth1" else None
    visual.proj.copy_(projection(saved, visual.proj.T, block).T)
    if block is not None:
        block.install(last)


class MaskClipProjection(nn.Module):
    def __init__(self, stock, head="maskclip_ft"):
        super().__init__()
        self.architecture = model_recipe(head)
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
        self.last_block = None
        if head == "maskclip_ft_depth1":
            self.last_block = LastValueBlock(visual.transformer.resblocks[-1]).requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def checkpoint_layers(self):
        layers = {"head": self.head}
        if self.last_block is not None:
            layers["last_block"] = self.last_block
        return layers

    def restore_layers(self, saved):
        weight = projection(saved, self.head.weight, self.last_block)
        self.head.load_state_dict({"weight": weight}, strict=True)

    def forward(self, rgb):
        patches = self.encoder.clip_dense(rgb)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            if self.last_block is not None:
                # clip_dense caches the penultimate output under no_grad. Replay the
                # actual dense value path, including the frozen post-normalization.
                tokens = self.last_block(self.encoder._hook["v"].detach().float())
                tokens = self.encoder.clip.visual.ln_post(tokens.permute(1, 0, 2)).permute(1, 0, 2)
                patches = tokens[:, 1:].transpose(1, 2).reshape_as(patches)
            features = self.head(patches.float().movedim(1, -1))
            cosine = F.normalize(features, dim=-1) @ F.normalize(self.text, dim=-1).T
            logits = cosine.movedim(-1, 1) * self.architecture["cosine_scale"]
            return F.interpolate(logits, rgb.shape[-2:], mode="bilinear", align_corners=False)


def _frozen_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class SmokeAudit:
    """Verify one actual optimizer update and the selected checkpoint, only in smoke."""

    def __init__(self, model):
        self.model = model
        self.frozen = _frozen_hash(model)
        self.parts = model.checkpoint_layers()
        self.stats = {}

    @torch.no_grad()
    def before_step(self, rgb):
        self.sample = rgb[:1].clone()
        self.before = {}
        for name, module in self.parts.items():
            params = list(module.parameters())
            norm = torch.stack([p.grad.float().norm() for p in params]).norm()
            if not torch.isfinite(norm) or norm.item() == 0:
                raise RuntimeError(f"Missing finite nonzero gradient · {name}")
            self.before[name] = [p.clone() for p in params]
            self.stats[name] = dict(gradient_norm=norm.item(), parameters=sum(p.numel() for p in params))

    @torch.no_grad()
    def after_step(self):
        for name, module in self.parts.items():
            delta = torch.stack([(p - old).abs().max() for p, old in zip(module.parameters(), self.before[name])]).max()
            if not torch.isfinite(delta) or delta.item() == 0:
                raise RuntimeError(f"No finite weight update · {name}")
            self.stats[name]["max_abs_delta"] = delta.item()
            print(f"MaskCLIP · {name} · {self.stats[name]}", flush=True)
        del self.before

    @torch.no_grad()
    def verify_reload(self, saved):
        # A smoke run always selects its single epoch. Clear both parts so a
        # missing restore cannot pass by leaving the trained state in memory.
        self.model.eval()
        before = self.model(self.sample)
        for module in self.parts.values():
            for parameter in module.parameters():
                parameter.zero_()
        self.model.restore_layers(saved)
        after = self.model(self.sample)
        if (not torch.isfinite(before).all() or not torch.isfinite(after).all()
                or not torch.allclose(before, after, rtol=1e-5, atol=1e-5)):
            raise RuntimeError("MaskCLIP eval output changed after best.pth reload")
        if _frozen_hash(self.model) != self.frozen:
            raise RuntimeError("Frozen weights changed during MaskCLIP smoke")
        delta = (before - after).abs().max().item()
        print(f"MaskCLIP · замороженные веса совпадают · после загрузки max |Δ| {delta}", flush=True)
        return dict(parts=self.stats, device=str(self.sample.device), torch=str(torch.__version__),
                    eval_max_abs_delta=delta, frozen_sha256=self.frozen, frozen_unchanged=True)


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
    model = MaskClipProjection(stock, recipe["head"])
    counts = {key: sum(p.numel() for p in layer.parameters() if p.requires_grad)
              for key, layer in model.checkpoint_layers().items()}
    frozen = not any(p.requires_grad for p in model.encoder.parameters())
    if frozen != (model.last_block is None) or sum(counts.values()) != sum(
            p.numel() for p in model.parameters() if p.requires_grad):
        raise RuntimeError("MaskCLIP trainable layers disagree with the requested depth")
    provenance = dict(
        backbone="maskclip_vitb16", backbone_frozen=frozen,
        trainable=recipe["trainable"], trainable_by_part=counts,
        trainable_tensors={f"{k}.{n}": p.numel() for k, module in model.checkpoint_layers().items()
                           for n, p in module.named_parameters() if p.requires_grad},
        trainable_parameters=sum(counts.values()), depth=recipe.get("depth", 0),
        architecture=recipe, head=HEAD_DESCRIPTIONS[recipe["head"]],
        sources=_source_provenance(config["source_root"]),
        checkpoint=stock.metadata["provenance"]["files"]["clip_checkpoint"],
        num_classes=len(config["categories"]), device=str(device),
        prediction="independent sigmoid >= 0.5 on 100 * cosine", graph=False, downloads=False)
    if frozen:
        provenance["trainable_tensor"] = "head.weight"
    return model, provenance
