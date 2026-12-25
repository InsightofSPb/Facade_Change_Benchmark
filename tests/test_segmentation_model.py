"""CPU contracts for the frozen feature extractor and masked supervision."""
import importlib.util
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path


HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from facade_change.segmentation.model import FrozenDinoSegmenter, masked_multilabel_loss

    class TinyBackbone(nn.Module):
        patch_size = 14
        embed_dim = 6

        def __init__(self):
            super().__init__()
            self.project = nn.Conv2d(3, self.embed_dim, kernel_size=14, stride=14)
            self.dropout = nn.Dropout(0.5)
            self.last_input_shape = None

        def get_intermediate_layers(self, value, n, reshape):
            assert reshape
            self.last_input_shape = tuple(value.shape)
            features = self.dropout(self.project(value))
            return tuple(features * (index + 1) for index in range(n))


    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(16, 48)

        def forward(self, tokens):
            q, k, v = self.attn.qkv(tokens).chunk(3, dim=-1)
            return tokens + (q @ k.transpose(1, 2) / 4).softmax(-1) @ v


    class TinyDino(TinyBackbone):
        embed_dim = 16

        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(16)
            self.blocks = nn.ModuleList(TinyBlock() for _ in range(5))
            self.norm = nn.LayerNorm(16)

        def get_intermediate_layers(self, value, n, reshape):
            assert reshape and n == 4
            features = self.bn(self.project(value))
            self.last_grid = features.shape[-2:]
            tokens = features.flatten(2).transpose(1, 2)
            maps = []
            for block in self.blocks:
                tokens = block(tokens)
                maps.append(self.norm(tokens).transpose(1, 2).reshape_as(features))
            return maps[-n:]


@unittest.skipUnless(HAS_TORCH, "optional torch dependency is unavailable")
class FrozenDinoModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_three_modes_and_reload(self):
        from facade_change.segmentation.train import _save_checkpoint

        torch.manual_seed(42)
        backbone = TinyDino().eval()
        rgb = torch.rand(2, 3, 29, 43)
        labels = (torch.rand(2, 3, 29, 43) > .6).float()
        valid = torch.ones(2, 29, 43, dtype=torch.bool)
        probe = FrozenDinoSegmenter(deepcopy(backbone), 3).eval()
        with torch.no_grad():
            # Original linear path, independent of the new model's forward.
            x = F.pad((rgb - probe.rgb_mean) / probe.rgb_std, (0, 13, 0, 13), mode="reflect")
            maps = backbone.get_intermediate_layers(x, n=4, reshape=True)
            old = F.interpolate(probe.head(torch.cat(maps, dim=1)), (42, 56),
                                mode="bilinear", align_corners=False)[..., :29, :43]
            torch.testing.assert_close(probe(rgb), old, atol=1e-6, rtol=0)

        for head, rank in (("linear", 0), ("cnn", 0), ("linear", 8)):
            with self.subTest(head=head, rank=rank), tempfile.TemporaryDirectory() as folder:
                options = dict(head=head, lora_rank=rank)
                model = FrozenDinoSegmenter(deepcopy(backbone), 3, **options).eval()
                if head == "linear":
                    model.head.load_state_dict(probe.head.state_dict())
                    torch.testing.assert_close(model(rgb), old, atol=1e-6, rtol=0)
                self.assertEqual(model.lora_blocks, [1, 2, 3, 4] if rank else [])
                self.assertIsInstance(model.backbone.blocks[0].attn.qkv, nn.Linear)
                trainable = [p for p in model.parameters() if p.requires_grad]
                adapters = [p for p in model.backbone.parameters() if p.requires_grad]
                self.assertEqual(sum(p.numel() for p in adapters), 2048 if rank else 0)
                self.assertEqual(len(adapters), 16 if rank else 0)
                self.assertTrue(all(tuple(p.shape) in ((8, 16), (16, 8)) for p in adapters))
                state = model.backbone.state_dict(keep_vars=True)
                frozen = [(t, t.detach().clone()) for t in state.values() if not t.requires_grad]
                before = [p.detach().clone() for p in model.head.parameters()]
                optimizer = torch.optim.AdamW(trainable, lr=.001, weight_decay=.01)
                model.train()
                for step in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(rgb)
                    self.assertEqual(model.backbone.last_grid, (3, 4))
                    self.assertEqual(logits.shape, (2, 3, 29, 43))
                    masked_multilabel_loss(logits, labels, valid).backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in trainable))
                    for index in model.lora_blocks:
                        qkv = model.backbone.blocks[index].attn.qkv
                        self.assertEqual(set(qkv.adapters), {"q", "v"})
                        for a, b in qkv.adapters.values():
                            self.assertEqual(bool(a.weight.grad.abs().sum()), step == 1)
                            self.assertGreater(b.weight.grad.abs().sum().item(), 0)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.)
                    optimizer.step()
                self.assertFalse(model.backbone.training)
                self.assertTrue(all(torch.equal(t, ref) and t.grad is None for t, ref in frozen))
                self.assertTrue(any(not torch.equal(t, ref)
                                    for t, ref in zip(model.head.parameters(), before)))
                for index in model.lora_blocks:
                    qkv = model.backbone.blocks[index].attn.qkv
                    self.assertTrue(all(b.weight.any() for a, b in qkv.adapters.values()))
                    x = torch.rand(2, 12, 16)
                    self.assertTrue(torch.equal(qkv(x)[..., 16:32], qkv.base(x)[..., 16:32]))

                path = Path(folder) / "last.pth"
                _save_checkpoint(path, model, optimizer, 1, {"architecture": model.architecture},
                                 {}, .25)
                saved = torch.load(path, map_location="cpu", weights_only=True)
                restored = FrozenDinoSegmenter(deepcopy(backbone), 3, **options)
                restored.restore_layers(saved)
                reloaded = torch.optim.AdamW(p for p in restored.parameters() if p.requires_grad)
                reloaded.load_state_dict(saved["optimizer_state_dict"])
                torch.testing.assert_close(reloaded.state_dict(), optimizer.state_dict())
                with torch.no_grad():
                    torch.testing.assert_close(restored.eval()(rgb), model.eval()(rgb),
                                               atol=1e-6, rtol=0)

    def test_reject_invalid_architecture_and_missing_qkv(self):
        for head, rank in (("cnn", 8), ("other", 0), ("linear", -1), ("linear", True),
                           ("linear", 17)):
            with self.subTest(head=head, rank=rank), self.assertRaises(ValueError):
                FrozenDinoSegmenter(TinyDino(), 3, head=head, lora_rank=rank)
        with self.assertRaisesRegex(ValueError, "four final"):
            FrozenDinoSegmenter(TinyBackbone(), 3, lora_rank=2)
        backbone = TinyDino()
        backbone.blocks[-1].attn.qkv = nn.Linear(16, 32)
        with self.assertRaisesRegex(ValueError, "fused"):
            FrozenDinoSegmenter(backbone, 3, lora_rank=8)
        self.assertIsInstance(backbone.blocks[1].attn.qkv, nn.Linear)

    def assert_reuse_rejected(self, model, **options):
        rgb = torch.rand(2, 3, 29, 43)
        with torch.no_grad():
            before = model.eval()(rgb)
        modules = [(name, id(layer), layer.training) for name, layer in model.named_modules()]
        flags = [(id(p), p.requires_grad) for p in model.parameters()]
        state = deepcopy(model.state_dict())
        with self.assertRaisesRegex(ValueError, "fresh.*backbone"):
            FrozenDinoSegmenter(model.backbone, 3, **options)
        self.assertEqual(modules, [(name, id(layer), layer.training)
                                   for name, layer in model.named_modules()])
        self.assertEqual(flags, [(id(p), p.requires_grad) for p in model.parameters()])
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(model(rgb), before, rtol=0, atol=0)

    def test_lora_cannot_modify_an_existing_frozen_probe(self):
        for head in ("linear", "cnn"):
            with self.subTest(head=head):
                probe = FrozenDinoSegmenter(TinyDino(), 3, head=head)
                self.assert_reuse_rejected(probe, lora_rank=8)

    def test_existing_lora_cannot_be_frozen_by_another_probe(self):
        for head in ("linear", "cnn"):
            with self.subTest(head=head):
                model = FrozenDinoSegmenter(TinyDino(), 3, lora_rank=8)
                self.assert_reuse_rejected(model, head=head)
                self.assertEqual(sum(p.numel() for p in model.backbone.parameters()
                                     if p.requires_grad), 2048)

    def test_forward_backward_freezes_backbone_and_restores_shape(self):
        model = FrozenDinoSegmenter(TinyBackbone(), 3).train()
        self.assertFalse(model.backbone.training)
        self.assertTrue(model.head.training)
        before = {key: tensor.clone() for key, tensor in model.backbone.state_dict().items()}
        rgb = torch.rand(2, 3, 29, 35)
        logits = model(rgb)
        self.assertEqual(tuple(logits.shape), (2, 3, 29, 35))
        self.assertEqual(model.backbone.last_input_shape, (2, 3, 42, 42))
        target = torch.zeros_like(logits)
        target[:, 0] = 1
        loss = masked_multilabel_loss(logits, target, torch.ones(2, 29, 35, dtype=torch.bool))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.backbone.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.head.parameters()))
        for key, value in model.backbone.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_output_coordinates_upsample_before_removing_padding(self):
        model = FrozenDinoSegmenter(TinyBackbone(), 2).eval()
        rgb = torch.rand(1, 3, 29, 35)
        with torch.no_grad():
            actual = model(rgb)
            normalized = (rgb - model.rgb_mean) / model.rgb_std
            padded = F.pad(normalized, (0, 7, 0, 13), mode="reflect")
            features = model.backbone.get_intermediate_layers(padded, n=4, reshape=True)
            expected = F.interpolate(model.head(torch.cat(features, dim=1)),
                                     size=(42, 42), mode="bilinear", align_corners=False)[..., :29, :35]
        torch.testing.assert_close(actual, expected)

    def test_tiny_dimension_uses_replication_and_valid_shape(self):
        model = FrozenDinoSegmenter(TinyBackbone(), 2).eval()
        with torch.no_grad():
            logits = model(torch.rand(1, 3, 1, 2))
        self.assertEqual(tuple(logits.shape), (1, 2, 1, 2))
        self.assertTrue(torch.isfinite(logits).all())

    def test_loss_ignores_unknown_pixels_and_preserves_overlap(self):
        logits = torch.randn(1, 3, 4, 4, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[:, :2, 1:3, 1:3] = 1  # Two classes share the same pixels.
        valid = torch.zeros(1, 4, 4, dtype=torch.bool)
        valid[:, 1:3, 1:3] = True
        changed = logits.detach().clone()
        changed.masked_fill_(~valid.unsqueeze(1), 50)
        loss = masked_multilabel_loss(logits, targets, valid)
        torch.testing.assert_close(loss, masked_multilabel_loss(changed, targets, valid))
        loss.backward()
        self.assertTrue((logits.grad.masked_select(~valid.unsqueeze(1))).eq(0).all())
        self.assertTrue((logits.grad[:, :2, 1:3, 1:3] < 0).all())
        self.assertTrue((logits.grad[:, 2, 1:3, 1:3] > 0).all())

    def test_empty_support_has_zero_loss_and_gradient(self):
        logits = torch.randn(2, 3, 4, 4, requires_grad=True)
        loss = masked_multilabel_loss(logits, torch.zeros_like(logits),
                                     torch.zeros(2, 1, 4, 4, dtype=torch.bool))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_head_can_learn_a_small_multilabel_batch(self):
        model = FrozenDinoSegmenter(TinyBackbone(), 3).train()
        rgb = torch.rand(2, 3, 28, 28)
        targets = torch.zeros(2, 3, 28, 28)
        targets[:, :2] = 1
        valid = torch.ones(2, 28, 28, dtype=torch.bool)
        optimizer = torch.optim.Adam(model.head.parameters(), lr=0.05)
        initial = masked_multilabel_loss(model(rgb), targets, valid).item()
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            loss = masked_multilabel_loss(model(rgb), targets, valid)
            loss.backward()
            optimizer.step()
        final = masked_multilabel_loss(model(rgb), targets, valid).item()
        self.assertLess(final, initial * 0.6)


if __name__ == "__main__":
    unittest.main()
