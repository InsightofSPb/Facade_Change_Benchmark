"""One-reference, normal-bank and causal patch retrieval, plus paired Dinomaly2-B."""
from __future__ import annotations

from collections import OrderedDict
from functools import partial
import importlib
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import file_provenance, mask_scores, validate_rgb_inputs
from .dinov2 import _checkpoint, _freeze, _load_dino
from ..io import load_rgb

assets = importlib.import_module("..2026-12-29_cd_extensions", __package__)


def normalized(images, device):
    x = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32) / 255.
    x = (x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])
    return x.permute(0, 3, 1, 2).contiguous()


def tokens(model, images, device):
    feats = model.forward_features(normalized(images, device))["x_norm_patchtokens"]
    return F.normalize(feats.float(), dim=-1)


def _head(settings):
    info = file_provenance(settings["head_checkpoint"])
    if info["sha256"] != settings["head_sha256"]:
        raise ValueError("Anomaly model or bank does not match the recorded training run")
    return _checkpoint(info["path"])[0], info


def _project(patches, valid, support):
    """Extend to patch boundaries without treating missing geometry as a zero score."""
    if not valid.any():
        raise ValueError("No complete 14x14 patch on common support")
    grid = patches.reshape(valid.shape).float().cpu().numpy()
    if not valid.all():
        _, labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        grid = grid[valid][labels - 1]
    result = cv2.resize(grid, support.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return mask_scores(result.clip(0, 1), support)


def complete_patches(mask):
    h, w = mask.shape
    if h % 14 or w % 14:
        raise ValueError("AnomalyDINO needs native crop dimensions divisible by 14")
    return mask.reshape(h // 14, 14, w // 14, 14).all(axis=(1, 3))


class AnomalyDINO:
    """Nearest normalized DINOv2 tokens, with geometry-only query context."""

    def __init__(self, method, settings):
        assets.verify(settings)
        self.method = method
        self.device = settings["device"]
        model, provenance = _load_dino(settings["source_root"], settings["checkpoint_path"])
        self.model = _freeze(model, self.device)
        self.cache = OrderedDict()
        self.metadata = dict(method=method, device=self.device, output_kind="score", **provenance,
                             backbone="dinov2_vits14", implementation_version="anomalydino-facade-v1",
                             settings=dict(patch=14, complete_support=True, nearest_neighbors=1),
                             score_formula="(1 - max cosine(current, reference bank)) / 2")
        if method == "anomalydino_train":
            bank, info = _head(settings)
            self.bank = bank["tokens"].to(self.device).float()
            self.owners = np.asarray(bank["buildings"])
            self.origins = bank["origins"]
            if (not self.origins or len(self.origins) != len(self.bank)
                    or [r["building"] for r in self.origins] != self.owners.tolist()):
                raise ValueError("Invalid TRAIN bank or inconsistent crop origins")
            self.metadata.update(head_checkpoint=info, training_run=settings["training_run"],
                                 score_formula="abs(NN distance(current) - NN distance(anchor)) / 2")
            self.metadata["settings"].update(bank="TRAIN candidates", exclude_same_building=True,
                                             chronology="dated before query year", ids="zero-based crop and patch")
        else:
            bank = "anchor and strictly earlier years" if method == "anomalydino_history" else "anchor"
            self.metadata["settings"].update(bank=bank, patch_window=3)

    def _features(self, key, rgb):
        if key not in self.cache:
            self.cache[key] = tokens(self.model, [rgb], self.device)[0]
            if len(self.cache) > 96:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    @torch.inference_mode()
    def score_aligned(self, reference, source, support, context):
        validate_rgb_inputs(reference, source, support)
        valid = complete_patches(support)
        if not valid.any():
            raise ValueError("No complete 14x14 patch on common support")
        if self.method == "anomalydino_train":
            keep = np.array([i for i, r in enumerate(self.origins)
                             if r["building"] != context["building_id"]
                             and r["image"] not in context["images"]
                             and isinstance(r["year"], int) and r["year"] < context["year"]], dtype=int)
            if not len(keep):
                raise assets.NoTrainReference(
                    f"No independent TRAIN reference before {context['year']} for {context['building_id']}")
        ref = self._features(context["reference_sha256"], reference)
        query = self._features(context["source_sha256"], source)
        if self.method == "anomalydino_train":
            bank = self.bank[torch.as_tensor(keep, device=self.device)].flatten(0, 1)
            neighbors, idx = (torch.cat([ref, query]) @ bank.T).max(dim=1)
            first, last = neighbors.chunk(2)
            indexes = idx.cpu().numpy().reshape(2, *valid.shape)
            self.evidence = dict(neighbor_crop=keep[indexes // self.bank.shape[1]].astype(np.int32),
                                 neighbor_patch=(indexes % self.bank.shape[1]).astype(np.int32),
                                 patch_valid=valid)
            self.provenance = {str(i): self.origins[i] for i in np.unique(self.evidence["neighbor_crop"][:, valid])}
            result = (first - last).abs() * .5
        else:
            similarity, patch = self._local_max(query, ref, valid)
            owner = torch.zeros_like(patch)
            self.provenance = {"0": context["reference_sha256"]}
            for i, item in enumerate(context["past"], 1):
                rgb = item["rgb"] if isinstance(item["rgb"], np.ndarray) else load_rgb(item["rgb"])[0]
                previous = self._features(item["sha256"], rgb)
                past_valid = complete_patches(item["support"] & support)
                other, neighbor = self._local_max(query, previous, past_valid)
                better = other > similarity
                owner[better], patch[better] = i, neighbor[better]
                similarity = torch.maximum(similarity, other)
                self.provenance[str(i)] = item["id"]
            self.evidence = dict(neighbor_crop=owner.cpu().numpy().reshape(valid.shape).astype(np.int32),
                                 neighbor_patch=patch.cpu().numpy().reshape(valid.shape).astype(np.int32),
                                 patch_valid=valid)
            result = (1 - similarity) * .5
        return _project(result, valid, support)

    @staticmethod
    def _local_max(query, bank, valid):
        # A patch can match a one-token registration displacement. Ignore padded neighbors.
        h, w = valid.shape
        mask = torch.as_tensor(valid, device=query.device, dtype=query.dtype)
        ok = F.unfold(mask[None, None], 3, padding=1).bool().reshape(9, -1)
        nearby = F.unfold(bank.T.reshape(1, -1, h, w), 3, padding=1).reshape(bank.shape[1], 9, -1)
        sims = torch.einsum("nd,drn->rn", query, nearby)
        values, offsets = sims.masked_fill(~ok, -2).max(dim=0)
        index = torch.arange(h * w, device=query.device) + (offsets // 3 - 1) * w + offsets % 3 - 1
        return values, index


def upstream_module(root, package, name):
    """Give the upstream packages unique names to keep their relative imports local."""
    folder = Path(root) / package
    namespace = "_facade_dinomaly2_" + package
    if namespace not in sys.modules:
        spec = importlib.util.spec_from_loader(namespace, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(folder)]
        sys.modules[namespace] = module
    elif sys.modules[namespace].__path__ != [str(folder)]:
        raise ValueError("Conflicting Dinomaly2 source roots")
    return importlib.import_module(f"{namespace}.{name}")


def build_dinomaly(settings, device):
    """Author Dinomaly2 reconstruction network with the Meta register-token backbone."""
    assets.verify(settings)
    vit = upstream_module(settings["source_root"], "models", "vision_transformer")
    uad = upstream_module(settings["source_root"], "models", "uad")
    encoder = torch.hub.load(settings["dino_root"], "dinov2_vitb14_reg", source="local", pretrained=False)
    encoder.load_state_dict(_checkpoint(settings["checkpoint_path"])[0], strict=True)
    if encoder.num_register_tokens != 4 or encoder.embed_dim != 768:
        raise ValueError("Expected DINOv2 ViT-B/14 with four register tokens")
    _freeze(encoder, device)
    bottleneck = nn.ModuleList([
        nn.Sequential(nn.Linear(768, 256), nn.Dropout(.4)),
        nn.Sequential(nn.Linear(256, 3072), nn.GELU(), nn.Dropout(.4), nn.Linear(3072, 768), nn.Dropout(.4)),
    ])
    decoder = nn.ModuleList([
        vit.Block(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True,
                  norm_layer=partial(nn.LayerNorm, eps=1e-8), attn=partial(vit.LinearAttention2, eps=1e-8))
        for _ in range(8)
    ])
    model = uad.Dinomaly(encoder, bottleneck, decoder, target_layers=list(range(2, 10)),
                         context_aware_recenter=True, use_get_intermediate=True)
    model.init_weights()
    return model.to(device), nn.ModuleList([bottleneck, decoder])


class DinomalyPair:
    def __init__(self, settings):
        self.device = settings["device"]
        self.model, trainable = build_dinomaly(settings, self.device)
        payload, info = _head(settings)
        trainable.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.block_tokens = None
        self.model.encoder.blocks[9].register_forward_hook(self._capture)
        self.metadata = dict(
            method="dinomaly2_b", device=self.device, output_kind="score",
            backbone="dinov2_vitb14_reg", checkpoint=file_provenance(settings["checkpoint_path"]),
            sources=[settings["code"], settings["encoder_code"]], head_checkpoint=info,
            training_run=settings["training_run"], implementation_version="dinomaly2-b-facade-v1",
            score_formula="absolute difference of two mean (1 - cosine) / 2 anomaly maps",
            settings=dict(blocks=list(range(2, 10)), epoch=payload["epoch"], context_aware_recenter=True,
                          control="block 9 zero-based / encoder norm / no CLS or 4 registers / "
                                  "(1-cosine)/2 / bilinear align_corners=False"))

    def _capture(self, module, inputs, output):
        self.block_tokens = self.model.encoder.norm(output)[:, 5:].float()

    @torch.inference_mode()
    def __call__(self, reference, source, support):
        validate_rgb_inputs(reference, source, support)
        if support.shape != (224, 224):
            raise ValueError("Dinomaly2-B expects the 224x224 CD grid")
        x = normalized([reference, source], self.device)
        inputs, outputs = self.model(x)
        anomaly = torch.stack([1 - F.cosine_similarity(a, b, dim=1)
                               for a, b in zip(inputs, outputs)]).mean(0) * .5
        maps = F.interpolate(anomaly[:, None], size=support.shape, mode="bilinear", align_corners=False)
        early, late = maps[:, 0].clamp(0, 1).cpu().numpy()
        a, b = self.block_tokens.unbind(0)
        self.block_tokens = None
        control = (1 - F.cosine_similarity(a, b, dim=-1)).reshape(1, 1, 16, 16) * .5
        control = F.interpolate(control, size=support.shape, mode="bilinear", align_corners=False)
        self.evidence = dict(anomaly_early=mask_scores(early, support), anomaly_late=mask_scores(late, support),
                             anomaly_signed=np.where(support, late - early, np.nan).astype(np.float32),
                             dinov2_b_reg=mask_scores(control[0, 0].clamp(0, 1).cpu().numpy(), support))
        return mask_scores(np.abs(late - early), support)
