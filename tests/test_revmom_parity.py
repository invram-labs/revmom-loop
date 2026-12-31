"""Unit tests for RevMomLoop numerical gradient checks (R=8..128), checkpoint/RevNet baselines, BPE scaling, and receipts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from revmom_loop import LoopedTransformerLM, RevMomLoopedBlock


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRevMomParity(unittest.TestCase):
    def test_unit_gain_invariant(self) -> None:
        torch.manual_seed(42)
        mod = RevMomLoopedBlock(d=64, n_heads=4, num_iters=12, unit_gain=True, use_bf16=False)
        beta, alpha = mod.get_beta_alpha()
        self.assertTrue(torch.all((beta > 0.84) & (beta < 0.97)))
        self.assertLess(float((alpha + beta - 1.0).abs().max().item()), 1e-6)

    def test_grad_agreement_r8_r24_r64_r128(self) -> None:
        for unit_gain in (True, False):
            for input_injection in (False, True):
                for r_steps in (8, 24, 64, 128):
                    with self.subTest(unit_gain=unit_gain, input_injection=input_injection, r_steps=r_steps):
                        torch.manual_seed(777)
                        mod = RevMomLoopedBlock(
                            d=64,
                            n_heads=4,
                            num_iters=r_steps,
                            unit_gain=unit_gain,
                            input_injection=input_injection,
                            loop_film=True,
                            anchor_every=24,
                            use_bf16=False,
                        )
                        with torch.no_grad():
                            mod.film_scale.normal_(0.0, 0.02)
                            mod.film_shift.normal_(0.0, 0.02)

                        x0_ref = torch.randn(2, 16, 64, requires_grad=True)
                        x0_rev = x0_ref.detach().clone().requires_grad_(True)

                        params = [p for p in mod.parameters() if p.requires_grad]

                        out_ref = mod.forward_reference(x0_ref, num_iters=r_steps)
                        g_ref = torch.autograd.grad(out_ref.square().mean(), [x0_ref] + params)
                        flat_ref = torch.cat([g.reshape(-1) for g in g_ref])

                        out_rev = mod(x0_rev, num_iters=r_steps)
                        g_rev = torch.autograd.grad(out_rev.square().mean(), [x0_rev] + params)
                        flat_rev = torch.cat([g.reshape(-1) for g in g_rev])

                        fwd_err = float((out_ref - out_rev).abs().max().item())
                        grad_cos = float(
                            F.cosine_similarity(flat_ref.double().unsqueeze(0), flat_rev.double().unsqueeze(0)).item()
                        )
                        rel_l2 = float(
                            (flat_ref.double() - flat_rev.double()).norm().item()
                            / (flat_ref.double().norm().item() + 1e-12)
                        )

                        self.assertEqual(fwd_err, 0.0)
                        self.assertGreaterEqual(grad_cos, 0.999999)
                        self.assertLess(rel_l2, 1.5e-4)

    def test_checkpoint_and_revnet_half_baselines(self) -> None:
        torch.manual_seed(1234)
        m_full = LoopedTransformerLM(
            vocab_size=256, d=64, n_heads=4, mode="huginn_full", num_iters=12, use_bf16=False, bpe_tied_scaling=True
        )
        m_ckpt = LoopedTransformerLM(
            vocab_size=256, d=64, n_heads=4, mode="huginn_ckpt", num_iters=12, use_bf16=False, bpe_tied_scaling=True
        )
        m_ckpt.load_state_dict(m_full.state_dict())

        idx = torch.randint(0, 256, (2, 16))
        tgt = torch.randint(0, 256, (2, 16))
        l_full = m_full.forward_loss(idx, tgt, ce_chunk=8)
        l_ckpt = m_ckpt.forward_loss(idx, tgt, ce_chunk=8)
        self.assertLess(abs(float(l_full.item() - l_ckpt.item())), 1e-6)

        l_full.backward()
        l_ckpt.backward()
        gf = torch.cat([p.grad.reshape(-1).double() for p in m_full.parameters() if p.grad is not None])
        gc = torch.cat([p.grad.reshape(-1).double() for p in m_ckpt.parameters() if p.grad is not None])
        self.assertGreaterEqual(float(F.cosine_similarity(gf.unsqueeze(0), gc.unsqueeze(0)).item()), 0.9999999)

        # Verify iso-parameter RevNet half-width split model executes cleanly and matches paper D=384 param count (<0.01%)
        m_rev = LoopedTransformerLM(
            vocab_size=256, d=64, n_heads=4, mode="revnet_half", num_iters=12, use_bf16=False, bpe_tied_scaling=True
        )
        l_rev = m_rev.forward_loss(idx, tgt, ce_chunk=8)
        l_rev.backward()
        self.assertIsNotNone(m_rev.emb.weight.grad)

        p_full_384 = sum(
            p.numel()
            for p in LoopedTransformerLM(vocab_size=16384, d=384, n_heads=6, mode="huginn_full", use_bf16=False).parameters()
        )
        p_rev_384 = sum(
            p.numel()
            for p in LoopedTransformerLM(vocab_size=16384, d=384, n_heads=6, mode="revnet_half", use_bf16=False).parameters()
        )
        self.assertEqual(p_full_384, 8356992)
        self.assertEqual(p_rev_384, 8356608)

    def test_bpe_tied_embedding_unit_scale_rule(self) -> None:
        torch.manual_seed(99)
        d = 384
        v = 16384
        mod = LoopedTransformerLM(
            vocab_size=v, d=d, n_heads=6, mode="revmom_huginn_unit", num_iters=4, use_bf16=False, bpe_tied_scaling=True
        )
        self.assertAlmostEqual(mod.emb_scale, math.sqrt(float(d)), places=5)
        idx = torch.randint(0, v, (4, 64))
        x0 = mod.emb(idx) * mod.emb_scale
        x0_rms = float(x0.square().mean().sqrt().item())
        self.assertGreater(x0_rms, 0.90)
        self.assertLess(x0_rms, 1.10)
        with torch.no_grad():
            logits = mod.head(mod.norm(x0))
            logit_std = float(logits.std().item())
        self.assertGreater(logit_std, 0.85)
        self.assertLess(logit_std, 1.15)

    def test_full_depth_credit_reaches_step_zero(self) -> None:
        """Verify step-0 FiLM parameters receive exact non-zero credit even at R=32 (unlike TruncBPTT-8)."""
        torch.manual_seed(2026)
        mod = RevMomLoopedBlock(
            d=64, n_heads=4, num_iters=32, unit_gain=False, input_injection=True, loop_film=True, use_bf16=False
        )
        x0 = torch.randn(2, 12, 64, requires_grad=True)
        out = mod(x0, num_iters=32)
        loss = out.square().mean()
        loss.backward()

        self.assertIsNotNone(mod.film_shift.grad)
        step0_grad_norm = float(mod.film_shift.grad[0].norm().item())
        self.assertGreater(step0_grad_norm, 1e-5)

    def test_receipt_and_license_hygiene(self) -> None:
        lic_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("BSD-3-Clause-Clear", lic_text)
        self.assertIn("NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS", lic_text)

        for fname in ("exp_i_revmom_looped_receipt.json", "revmom_hardened_checkpoint_and_bpe_3060_receipt.json"):
            rec_path = REPO_ROOT / "receipts" / fname
            raw = rec_path.read_text(encoding="utf-8")
            self.assertNotIn("/" + "home/", raw)
            self.assertNotIn("/" + "content/", raw)
            self.assertNotIn("/" + "models/", raw)

        rec1 = json.loads((REPO_ROOT / "receipts" / "exp_i_revmom_looped_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(rec1["seeds"], [42, 777, 2026])
        r64 = rec1["benchmark3_revmom_vram_and_grad_parity"]["vram_curve"][-1]
        self.assertEqual(r64["R"], 64)
        self.assertEqual(r64["savings_vs_full_x"], 15.95)

        rec2 = json.loads(
            (REPO_ROOT / "receipts" / "revmom_hardened_checkpoint_and_bpe_3060_receipt.json").read_text(encoding="utf-8")
        )
        self.assertEqual(rec2["deep_gradient_parity_R24_64_128"]["unit_R128"]["grad_cos"], 1.0)
        self.assertEqual(rec2["deep_gradient_parity_R24_64_128"]["free_R128"]["grad_cos"], 1.0)
        r128_paper = rec2["upgrade1a_checkpoint_table_paper_shape"][-1]
        self.assertEqual(r128_paper["R"], 128)
        self.assertEqual(r128_paper["act_vram_savings_vs_ckpt_x"], 2.94)
        r128_flex = rec2["upgrade1b_2a_103M_single_gpu_oom_flex"][-1]
        self.assertEqual(r128_flex["R"], 128)
        self.assertEqual(r128_flex["act_vram_savings_vs_ckpt_x"], 3.29)
        bpe = rec2["upgrade2b_real_bpe_3seed_convergence"]["summary"]
        self.assertEqual(bpe["M4a_RevMomLoop_UnitGain"]["mean_ppl_1x"], 281.57)
        self.assertEqual(bpe["M4b_RevMomLoop_FreeAlpha"]["mean_ppl_1x"], 291.52)
        self.assertEqual(bpe["M0_Full_BPTT"]["mean_ppl_1x"], 295.32)
        self.assertEqual(bpe["M1_PyTorch_Checkpoint"]["mean_ppl_1x"], 295.32)
        self.assertEqual(bpe["M3_RevNet_HalfSplit"]["mean_ppl_1x"], 299.72)
        self.assertEqual(bpe["M2_Huginn_TruncBPTT_8"]["mean_ppl_1x"], 489.05)


if __name__ == "__main__":
    unittest.main()
