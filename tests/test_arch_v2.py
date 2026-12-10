"""Tests for v2 and v3 changes."""
import unittest

import torch

from model import MiniPLE, MiniPLEConfig


def build(**flags):
    torch.manual_seed(0)
    model = MiniPLE(MiniPLEConfig(attn_backend="sdpa", loss_backend="chunked", max_seq_len=32, **flags))
    torch.manual_seed(1)
    for block in model.blocks:
        torch.nn.init.normal_(block.attn.out_proj.weight, std=0.02)
        torch.nn.init.normal_(block.mlp.fc2.weight, std=0.02)
    return model


class ArchV2Test(unittest.TestCase):
    def test_defaults_are_the_assignment_model(self):
        cfg = MiniPLEConfig()
        self.assertFalse(cfg.value_residual)
        self.assertFalse(cfg.unet_skips)
        self.assertEqual(MiniPLE(cfg).num_parameters(), 146_496_016)

    def test_parameter_overhead_is_tiny(self):
        model = MiniPLE(MiniPLEConfig(value_residual=True, unet_skips=True))
        self.assertEqual(model.num_parameters() - 146_496_016, 17 * 2 + 9)
        self.assertIsNone(model.blocks[0].attn.value_lambdas)

    def test_initial_model_equals_control(self):
        ids = torch.randint(0, 32_768, (2, 32), generator=torch.Generator().manual_seed(2))
        base = build()._decoder(ids)
        for flags in ({"value_residual": True}, {"unet_skips": True},
                      {"value_residual": True, "unet_skips": True}):
            self.assertTrue(torch.equal(build(**flags)._decoder(ids), base), flags)

    def test_new_scalars_receive_gradients(self):
        model = build(value_residual=True, unet_skips=True)
        ids = torch.randint(0, 32_768, (2, 32), generator=torch.Generator().manual_seed(3))
        model._decoder(ids).pow(2).mean().backward()
        self.assertTrue(model.skip_weights.grad.abs().sum() > 0)
        self.assertTrue(model.blocks[5].attn.value_lambdas.grad.abs().sum() > 0)

    def test_checkpoint_config_round_trip(self):
        cfg = MiniPLEConfig(value_residual=True, unet_skips=True)
        from dataclasses import asdict
        again = MiniPLEConfig.from_checkpoint(asdict(cfg))
        self.assertTrue(again.value_residual and again.unet_skips)
        old = asdict(MiniPLEConfig())
        old.pop("value_residual"); old.pop("unet_skips")
        self.assertFalse(MiniPLEConfig.from_checkpoint(old).value_residual)


if __name__ == "__main__":
    unittest.main()


class ArchV3Test(unittest.TestCase):
    def test_gated_attention_starts_as_identity(self):
        ids = torch.randint(0, 32_768, (2, 32), generator=torch.Generator().manual_seed(4))
        base = build(value_residual=True, unet_skips=True)._decoder(ids)
        gated = build(value_residual=True, unet_skips=True, gated_attention=True)
        self.assertTrue(torch.equal(gated._decoder(ids), base))
        extra = gated.num_parameters() - build(value_residual=True, unet_skips=True).num_parameters()
        cfg = MiniPLEConfig()
        self.assertEqual(extra, cfg.n_layers * cfg.d_model * cfg.n_heads * cfg.head_dim)
        self.assertLess(gated.num_parameters(), 161_100_000)

    def test_gate_receives_gradient(self):
        model = build(gated_attention=True)
        ids = torch.randint(0, 32_768, (2, 32), generator=torch.Generator().manual_seed(5))
        model._decoder(ids).pow(2).mean().backward()
        self.assertTrue(model.blocks[3].attn.gate_proj.weight.grad.abs().sum() > 0)

    def test_ln_scaling_factors(self):
        model = MiniPLE(MiniPLEConfig(ln_scaling=True))
        self.assertEqual(model.blocks[0].attn.ln_scale, 1.0)
        self.assertAlmostEqual(model.blocks[3].mlp.ln_scale, 0.5)
        self.assertAlmostEqual(model.blocks[17].attn.ln_scale, 1 / 18 ** 0.5)
        self.assertEqual(MiniPLE(MiniPLEConfig()).blocks[5].attn.ln_scale, 1.0)

    def test_cautious_weight_decay_masks_by_sign(self):
        from muon import update_bucket
        w = [torch.tensor([[1.0, -1.0], [2.0, -2.0]]), torch.tensor([[0.5, 0.5], [-0.5, -0.5]])]
        g = [torch.tensor([[1.0, 1.0], [-1.0, -1.0]]), torch.tensor([[1.0, -1.0], [1.0, -1.0]])]
        b = [torch.zeros(2, 2), torch.zeros(2, 2)]
        plain = [x.clone() for x in w]
        cautious = [x.clone() for x in w]
        u = update_bucket(plain, [x.clone() for x in g], [x.clone() for x in b], 0.1, 0.0, 0.5, 5)
        update_bucket(cautious, [x.clone() for x in g], [x.clone() for x in b], 0.1, 0.0, 0.5, 5, True)
        scale = 0.2 * 2 ** 0.5
        for wi, ui, ci in zip(w, u, cautious):
            mask = (torch.sign(wi) == torch.sign(ui)).float()
            expected = wi - wi * mask * 0.05 - ui.float() * 0.1 * scale
            self.assertTrue(torch.allclose(ci, expected, atol=1e-6))
