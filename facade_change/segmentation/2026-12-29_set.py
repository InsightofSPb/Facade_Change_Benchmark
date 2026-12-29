"""Facade adaptation of Yi et al. (arXiv:2407.18568, Eqs. 7–14) and its spatial control."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class TokenAdjustment(nn.Module):
    def __init__(self, width, count, hidden):
        super().__init__()
        self.tokens = nn.Parameter(torch.empty(count, width))
        nn.init.normal_(self.tokens, std=0.02)
        self.values = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.update = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        # Both controls start with the unchanged pretrained representation.
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, x, normalize=False):
        weights = ((x @ self.tokens.T) * (x.shape[-1] ** -0.5)).softmax(dim=-1)
        if normalize and not self.training:
            # Over spatial positions only. Never pool statistics across photographs.
            variance, mean = torch.var_mean(weights, dim=1, unbiased=False, keepdim=True)
            weights = (weights - mean) * torch.rsqrt(variance + 1e-6)
        return self.update(x + weights @ self.values(self.tokens))


class PatchAdapter(nn.Module):
    def __init__(self, width, recipe):
        super().__init__()
        self.spectral = recipe["transform"] == "fft2_amp_phase_ifft2_real"
        self.attention_optimization = True
        self.first = TokenAdjustment(width, recipe["tokens"], recipe["hidden"])
        self.second = TokenAdjustment(width, recipe["tokens"], recipe["hidden"])

    def forward(self, tokens, height, width):
        # Preserve CLS and any register tokens. AMP half FFT cannot handle the
        # non-power-of-two grids of crops padded to multiples of 14.
        prefix, patches = tokens.split([tokens.size(1) - height * width, height * width], dim=1)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            x = patches.float()
            if self.spectral:
                spectrum = torch.fft.fft2(x.unflatten(1, (height, width)), dim=(1, 2)).flatten(1, 2)
                amplitude = spectrum.abs()
                # The phase derivative is undefined at zero. Bypass those bins.
                active = amplitude > 1e-6
                phase = torch.angle(torch.where(active, spectrum, 1.0))
                correction = self.first(amplitude, normalize=self.attention_optimization)
                amplitude = (amplitude + correction).clamp_min(0)
                phase = phase + self.second(phase)
                adjusted = torch.where(active, torch.polar(amplitude, phase), spectrum)
                # Taking the real part projects the learned full spectrum onto
                # conjugate symmetry, including DC and Nyquist frequencies.
                grid = adjusted.unflatten(1, (height, width))
                x = torch.fft.ifft2(grid, dim=(1, 2)).real.flatten(1, 2)
            else:
                x = x + (self.first(x, normalize=True) + self.second(x)) * 0.5
        return torch.cat((prefix, x.to(tokens.dtype)), dim=1)


class AdaptedBlocks(nn.ModuleList):
    """Run the original DINO blocks in order and feed each update to the next block."""

    def __init__(self, backbone, recipe):
        blocks = getattr(backbone, "blocks", ())
        if (len(blocks) < 4 or getattr(backbone, "chunked_blocks", False)
                or not callable(getattr(backbone, "prepare_tokens_with_masks", None))
                or not callable(getattr(backbone, "norm", None))):
            raise ValueError("SET and spatial require an unchunked DINOv2 backbone with patch tokens")
        super().__init__(PatchAdapter(backbone.embed_dim, recipe) for _ in blocks)

    def forward(self, backbone, rgb, count):
        height, width = (s // backbone.patch_size for s in rgb.shape[-2:])
        tokens = backbone.prepare_tokens_with_masks(rgb)
        outputs = []
        for i, (block, adapter) in enumerate(zip(backbone.blocks, self)):
            if self.training and torch.is_grad_enabled():
                # Non-reentrant checkpointing keeps parameter gradients even for
                # the first adapter, whose input comes from a frozen layer.
                tokens = checkpoint(block, tokens, use_reentrant=False)
                tokens = checkpoint(adapter, tokens, height, width, use_reentrant=False)
            else:
                tokens = adapter(block(tokens), height, width)
            if i >= len(self) - count:
                patches = backbone.norm(tokens)[:, -height * width:]
                outputs.append(patches.transpose(1, 2).reshape(rgb.size(0), -1, height, width))
        return outputs
