#!/usr/bin/env python3
"""Full reproduction suite for RevMomLoop vs. torch.utils.checkpoint, single-GPU OOM-flex, and 3-seed BPE convergence.

Clean-room standalone PyTorch benchmark script (`BSD-3-Clause-Clear`) reproducing:
1. FP32 gradient agreement at R = 24, 64, 128 (`grad_cos = 1.0000000`) plus
   iso-parameter `RevNet` half-width (`D/2 + D/2`) reversible parity.
2. Per-step `torch.utils.checkpoint` (`use_reentrant=False`) vs. `Full-BPTT` vs. `Trunc-8`
   vs. `RevMomLoop` across R = 8, 16, 32, 64, 128 (`B=8, T=256, D=384`).
3. Single-GPU (`12 GB`) large-width OOM-flex sweep (`B=6, T=2048, D=1024, H=16, V=32,768`,
   48.1M unique tied-embedding parameters, chunked cross-entropy) across R = 8, 16, 32, 64, 96, 128.
4. 16,384-vocab 3-seed (`42, 777, 2026`) BPE convergence benchmark (`R = 24`, 6 experimental arms)
   with tied-embedding unit-scale initialization (`emb std = 1/sqrt(d)`, `x0 = emb(idx) * sqrt(d)`).
"""

from __future__ import annotations

import argparse
import hashlib
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from revmom_loop import (
    FullAttnSubBlock,
    HalfWidthRevNetStepFn,
    LoopedTransformerLM,
    RevMomLoopFn,
    SharedTransformerBlock,
    WideSwiGLUSubBlock,
    build_std_rope,
    revmom_forward_reference,
)


def copy_shared_init(src: LoopedTransformerLM, dst: LoopedTransformerLM) -> None:
    """Copy step-0 embedding, norm, block, and adapter weights where the architecture permits."""
    with torch.no_grad():
        dst.emb.weight.copy_(src.emb.weight)
        dst.norm.w.copy_(src.norm.w)
        if src.block is not None and dst.block is not None:
            dst.block.load_state_dict(src.block.state_dict())
        if src.huginn_adapter is not None and dst.huginn_adapter is not None:
            dst.huginn_adapter.load_state_dict(src.huginn_adapter.state_dict())


def verify_deep_grad_parity(dev: torch.device, depths: Sequence[int] = (24, 64, 128)) -> Dict[str, Any]:
    print("\n" + "=" * 108, flush=True)
    print(f"[FP32 GRADIENT AGREEMENT] Verifying RevMomLoop vs Full-BPTT Reference across R={list(depths)}", flush=True)
    print("=" * 108, flush=True)
    out: Dict[str, Any] = {}
    for unit_gain, tag in ((True, "unit"), (False, "free")):
        for r_steps in depths:
            torch.manual_seed(2026)
            bsz, seq_len, d = 2, 64, 192
            block = SharedTransformerBlock(d, 4).to(dev)
            hug = nn.Linear(2 * d, d, bias=False).to(dev)
            beta_raw = nn.Parameter(torch.full((d,), -0.4, device=dev))
            alpha_raw = None if unit_gain else nn.Parameter(torch.full((d,), -0.8, device=dev))
            cos, sin = build_std_rope(d // 4, seq_len, dev)
            x0 = torch.randn(bsz, seq_len, d, device=dev, requires_grad=True)

            all_p = [x0, beta_raw] + ([] if unit_gain else [alpha_raw]) + list(block.parameters()) + list(hug.parameters())
            x_ref, v_ref = revmom_forward_reference(
                x0, beta_raw, alpha_raw, cos, sin, int(r_steps), False, unit_gain, block, hug, None, None
            )
            g_ref = torch.autograd.grad(x_ref.square().mean() + 0.1 * v_ref.square().mean(), all_p)
            v_ref_f = torch.cat([g.reshape(-1).double() for g in g_ref])

            ps_loop = tuple(list(block.parameters()) + list(hug.parameters()))
            x_rev, v_rev = RevMomLoopFn.apply(
                x0, beta_raw, alpha_raw, cos, sin, int(r_steps), False, unit_gain, 24, block, hug, None, None, *ps_loop
            )
            g_rev = torch.autograd.grad(x_rev.square().mean() + 0.1 * v_rev.square().mean(), all_p)
            v_rev_f = torch.cat([g.reshape(-1).double() for g in g_rev])

            fwd_err = float((x_ref - x_rev).abs().max().item())
            g_cos = float(F.cosine_similarity(v_ref_f.unsqueeze(0), v_rev_f.unsqueeze(0)).item())
            rel_l2 = float((v_ref_f - v_rev_f).norm().item() / (v_ref_f.norm().item() + 1e-12))
            k = f"{tag}_R{r_steps}"
            out[k] = {"max_fwd_err": fwd_err, "grad_cos": round(g_cos, 7), "grad_rel_L2": rel_l2}
            print(f"  [{k:10s}] max_fwd_err={fwd_err:.2e} | grad_cos={g_cos:.7f} | rel_L2={rel_l2:.2e}", flush=True)
            assert fwd_err < 1e-5 and g_cos > 0.99999, f"Parity failed on {k}: {out[k]}"

    torch.manual_seed(2026)
    d = 128
    d_h = 64
    attn_h = FullAttnSubBlock(d_h, 2).to(dev)
    mlp_h = WideSwiGLUSubBlock(d_h, 192).to(dev)
    in_ad = nn.Linear(d_h + d, d_h, bias=False).to(dev)
    cos_h, sin_h = build_std_rope(32, 32, dev)
    x0_h = torch.randn(2, 32, d, device=dev, requires_grad=True)
    ps_h = [x0_h] + list(attn_h.parameters()) + list(in_ad.parameters()) + list(mlp_h.parameters())

    x1_r, x2_r = x0_h[..., :d_h].float(), x0_h[..., d_h:].float()
    for _ in range(12):
        y1_r = x1_r + attn_h(in_ad(torch.cat([x2_r, x0_h.float()], dim=-1)), cos_h, sin_h).float()
        y2_r = x2_r + mlp_h(y1_r).float()
        x1_r, x2_r = y1_r, y2_r
    out_r = torch.cat([x1_r, x2_r], dim=-1)
    g_h_ref = torch.cat([g.reshape(-1).double() for g in torch.autograd.grad(out_r.square().mean(), ps_h)])

    out_rev = HalfWidthRevNetStepFn.apply(
        x0_h, cos_h, sin_h, 12, False, attn_h, mlp_h, in_ad, *tuple(ps_h[1:])
    )
    g_h_rev = torch.cat([g.reshape(-1).double() for g in torch.autograd.grad(out_rev.square().mean(), ps_h)])
    revnet_cos = float(F.cosine_similarity(g_h_ref.unsqueeze(0), g_h_rev.unsqueeze(0)).item())
    out["revnet_half_R12"] = {"max_fwd_err": float((out_r - out_rev).abs().max().item()), "grad_cos": round(revnet_cos, 7)}
    print(f"  [{'revnet_R12':10s}] max_fwd_err={out['revnet_half_R12']['max_fwd_err']:.2e} | grad_cos={revnet_cos:.7f}", flush=True)
    assert out["revnet_half_R12"]["max_fwd_err"] < 1e-5 and revnet_cos > 0.99999
    return out


def run_checkpoint_vs_revmom_table(
    dev: torch.device,
    depths: Sequence[int],
    bsz: int,
    seq_len: int,
    d: int,
    n_heads: int,
    vocab_size: int,
    anchor_every: int = 24,
    label_tag: str = "paper_shape",
) -> List[Dict[str, Any]]:
    print("\n" + "=" * 108, flush=True)
    print(
        f"[VRAM & SPEED — {label_tag}] Full-BPTT vs Trunc-8 vs PyTorch Checkpoint vs RevMomLoop "
        f"(B={bsz}, T={seq_len}, D={d}, H={n_heads}, V={vocab_size}, anchor_every={anchor_every})",
        flush=True,
    )
    print("=" * 108, flush=True)

    modes = [
        ("full_bptt", "huginn_full"),
        ("trunc8", "huginn_trunc"),
        ("pytorch_ckpt", "huginn_ckpt"),
        ("revmom_o1", "revmom_huginn_free"),
    ]
    rows: List[Dict[str, Any]] = []

    for r_steps in depths:
        row: Dict[str, Any] = {"R": int(r_steps), "B": bsz, "T": seq_len, "D": d, "V": vocab_size}
        for key, m_name in modes:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            model = None
            inp = tgt = loss = None
            try:
                model = LoopedTransformerLM(
                    vocab_size=vocab_size,
                    d=d,
                    n_heads=n_heads,
                    mode=m_name,
                    num_iters=int(r_steps),
                    trunc_k=8,
                    max_len=max(1024, seq_len + 16),
                    anchor_every=anchor_every,
                    use_bf16=True,
                    bpe_tied_scaling=True,
                ).to(dev)
                if r_steps == depths[0]:
                    row[f"{key}_params"] = sum(p.numel() for p in model.parameters())

                static_mb = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
                inp = torch.randint(0, vocab_size, (bsz, seq_len), device=dev)
                tgt = torch.randint(0, vocab_size, (bsz, seq_len), device=dev)

                if dev.type == "cuda" and (bsz * seq_len * d <= 8 * 256 * 512):
                    loss_w = model.forward_loss(inp, tgt)
                    loss_w.backward()
                    model.zero_grad(set_to_none=True)
                    del loss_w
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                    static_mb = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 1)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                loss = model.forward_loss(inp, tgt)
                loss.backward()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
                act_mb = round(max(0.0, peak_mb - static_mb), 1)
                row[f"{key}_peak_mb"] = peak_mb
                row[f"{key}_act_mb"] = act_mb
                row[f"{key}_ms"] = dt_ms
                row[f"{key}_fits_8gb"] = bool(peak_mb < 8192.0)
                row[f"{key}_status"] = "OK"
            except torch.OutOfMemoryError:
                row[f"{key}_peak_mb"] = None
                row[f"{key}_act_mb"] = None
                row[f"{key}_ms"] = None
                row[f"{key}_fits_8gb"] = False
                row[f"{key}_status"] = "OOM"
            finally:
                del model, inp, tgt, loss
                if dev.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()

        if row.get("pytorch_ckpt_peak_mb") and row.get("revmom_o1_peak_mb"):
            row["total_vram_savings_vs_ckpt_x"] = round(
                row["pytorch_ckpt_peak_mb"] / max(1.0, row["revmom_o1_peak_mb"]), 2
            )
            row["act_vram_savings_vs_ckpt_x"] = round(
                row["pytorch_ckpt_act_mb"] / max(1.0, row["revmom_o1_act_mb"]), 2
            )
        if row.get("full_bptt_peak_mb") and row.get("revmom_o1_peak_mb"):
            row["total_vram_savings_vs_full_x"] = round(
                row["full_bptt_peak_mb"] / max(1.0, row["revmom_o1_peak_mb"]), 2
            )

        def _fmt(k: str) -> str:
            if row.get(f"{k}_status") != "OK":
                return f"{'OOM (>12GB)':>18s}"
            return f"{row[f'{k}_peak_mb']:6.1f}MB/{row[f'{k}_ms']:5.0f}ms"

        print(
            f"  R={r_steps:3d} | Full: {_fmt('full_bptt')} | Trunc8: {_fmt('trunc8')} "
            f"| Ckpt: {_fmt('pytorch_ckpt')} | RevMom: {_fmt('revmom_o1')} "
            f"| ActSavings vs Ckpt: {row.get('act_vram_savings_vs_ckpt_x', 'n/a')}",
            flush=True,
        )
        rows.append(row)

    return rows


def load_or_build_disjoint_bpe_stream(
    corpus_dir: Optional[Path],
    target_vocab_cap: int = 16384,
    *, synthetic_selftest: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
    """Require a verified public corpus or explicit legacy tensors for real runs."""
    if corpus_dir is not None and (corpus_dir / "manifest.json").is_file():
        from reproduce_public_bpe import TAG, VOCAB, REVISION, FILES
        meta = json.loads((corpus_dir / "manifest.json").read_text())
        if (meta["corpus"] != TAG or meta["vocab_size"] != VOCAB or target_vocab_cap != VOCAB
                or meta["revision"] != REVISION or meta["source_sha256"] != FILES):
            raise ValueError("Unrecognized public BPE manifest")
        reference = Path(__file__).resolve().parent / "receipts" / "public_corpus_manifest.json"
        if meta != json.loads(reference.read_text()):
            raise ValueError("Local public BPE manifest differs from the release")
        splits = []
        for name, count in (("train", 2**21), ("validation", 2**16)):
            ids = torch.load(corpus_dir / (name+".pt"), map_location="cpu", weights_only=True)
            if ids.shape != (count,) or ids.dtype != torch.long or ids.min() < 0 or ids.max() >= VOCAB:
                raise ValueError(f"Invalid {name} tensor")
            digest = hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
            if digest != meta["splits"][name]["ids_sha256"]:
                raise ValueError(f"Unexpected {name} token digest")
            splits.append(ids)
        return splits[0], splits[1], VOCAB, TAG
    if corpus_dir is not None and (corpus_dir / "train_short.pt").is_file():
        tr_raw = torch.load(corpus_dir / "train_short.pt", map_location="cpu", weights_only=True).to(torch.long)
        if (corpus_dir / "train_long.pt").is_file():
            va_raw = torch.load(corpus_dir / "train_long.pt", map_location="cpu", weights_only=True).to(torch.long)
            val_flat = va_raw[-64:].reshape(-1)
        else:
            split = int(tr_raw.shape[0] * 0.9)
            val_flat = tr_raw[split:].reshape(-1)
            tr_raw = tr_raw[:split]
        train_flat = tr_raw[: min(4096, tr_raw.shape[0])].reshape(-1)

        max_id = int(max(train_flat.max().item(), val_flat.max().item())) + 1
        counts = torch.bincount(train_flat.clamp(min=0), minlength=max_id)
        k_keep = min(target_vocab_cap - 1, max_id)
        top_ids = torch.topk(counts, k=k_keep, largest=True, sorted=True).indices
        lut = torch.zeros(max_id, dtype=torch.long)
        lut[top_ids] = torch.arange(1, k_keep + 1, dtype=torch.long)
        tr_mapped = lut[train_flat.clamp(min=0, max=max_id - 1)].contiguous()
        va_mapped = lut[val_flat.clamp(min=0, max=max_id - 1)].contiguous()
        return tr_mapped, va_mapped, k_keep + 1, f"bpe_top{k_keep + 1}"

    if not synthetic_selftest or corpus_dir is not None:
        raise FileNotFoundError("No BPE data. Run reproduce_public_bpe.py or supply --corpus-dir.")
    g = torch.Generator(device="cpu").manual_seed(20261229)
    v_eff = min(target_vocab_cap, 2048)
    base_seq = torch.randint(1, v_eff, (32768,), generator=g, dtype=torch.long)
    for i in range(64, base_seq.numel()):
        if i % 5 == 0:
            base_seq[i] = (base_seq[i - 17] + base_seq[i - 31]) % (v_eff - 1) + 1
    return base_seq[:24576].contiguous(), base_seq[24576:].contiguous(), v_eff, f"selftest_structured_v{v_eff}"


@torch.no_grad()
def eval_bpe_ppl(
    model: LoopedTransformerLM, val_stream: torch.Tensor, seq_len: int, dev: torch.device, max_batches: int = 16
) -> Tuple[float, float]:
    model.eval()
    n_avail = (val_stream.numel() - 1) // seq_len
    n_eval = min(max_batches * 4, n_avail)
    assert n_eval >= 1
    xs = val_stream[: n_eval * seq_len].view(n_eval, seq_len)
    ys = val_stream[1 : 1 + n_eval * seq_len].view(n_eval, seq_len)
    tot_nll = 0.0
    tot_tok = 0
    bsz = 4
    for i in range(0, n_eval, bsz):
        xb = xs[i : i + bsz].to(dev)
        yb = ys[i : i + bsz].to(dev)
        loss = model.forward_loss(xb, yb)
        n_t = int(xb.numel())
        tot_nll += float(loss.item()) * n_t
        tot_tok += n_t
    ce = tot_nll / max(1, tot_tok)
    return round(ce, 4), round(math.exp(min(15.0, ce)), 2)


@torch.no_grad()
def _newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if (G.device.type != "cuda" or torch.cuda.is_bf16_supported()) else G.half()
    trans = X.size(0) > X.size(1)
    if trans:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if trans else X).to(G.dtype)


class MuonAdamW:
    """Identical Muon + AdamW optimizer across all 6 arms."""

    def __init__(self, model: nn.Module, lr_adam: float = 1.5e-3, lr_muon: float = 0.02, wd: float = 0.01):
        mp, ap_decay, ap_nodecay, mp_fast = [], [], [], []
        seen = set()
        for n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if "beta_raw" in n or "alpha_raw" in n:
                mp_fast.append(p)
            elif p.ndim == 2 and "emb" not in n and "head" not in n and "film" not in n:
                mp.append(p)
            elif p.ndim < 2 or "norm" in n or "emb" in n or "head" in n:
                ap_nodecay.append(p)
            else:
                ap_decay.append(p)
        self.mp = mp
        self.lr_m, self.wd = lr_muon, wd
        self.bufs = {p: torch.zeros_like(p) for p in mp}
        groups = []
        if ap_decay:
            groups.append({"params": ap_decay, "lr": lr_adam, "weight_decay": wd})
        if ap_nodecay:
            groups.append({"params": ap_nodecay, "lr": lr_adam, "weight_decay": 0.0})
        if mp_fast:
            groups.append({"params": mp_fast, "lr": lr_adam * 4.0, "weight_decay": 0.0})
        self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        self.base_lrs = [g["lr"] for g in self.adam.param_groups]
        self.scale = 1.0

    def set_scale(self, s: float) -> None:
        self.scale = s
        for g, blr in zip(self.adam.param_groups, self.base_lrs):
            g["lr"] = blr * s

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.mp:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        lr = self.lr_m * self.scale
        for p in self.mp:
            if p.grad is None:
                continue
            b = self.bufs[p]
            b.mul_(0.95).add_(p.grad)
            u = p.grad + 0.95 * b
            p.mul_(1.0 - lr * self.wd).add_(_newton_schulz5(u), alpha=-lr * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def capture_training_pass(model, batch, opt):
    """Capture forward/backward only. Validate replay against eager for a new batch."""
    def execute(x):
        opt.zero_grad(set_to_none=True)
        loss = model.forward_loss(x[:, :-1], x[:, 1:])
        loss.backward()
        return loss, [p.grad for p in model.parameters()]

    static = batch.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            execute(static)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            loss, grads = execute(static)
        static.copy_(batch.flip(1))
        graph.replay()
        expected, eager_grads = execute(static)
        if not torch.allclose(loss, expected, atol=1e-5, rtol=1e-6):
            raise RuntimeError("CUDA graph loss differs from eager")
        for g, ref in zip(grads, eager_grads):
            if g is None and ref is None:
                continue
            torch.testing.assert_close(g, ref, atol=1e-6, rtol=1e-5)
    torch.cuda.current_stream().wait_stream(stream)

    def replay(seq):
        static.copy_(seq)
        graph.replay()
        for p, g in zip(model.parameters(), grads):
            p.grad = g
        return loss
    return replay


def run_bpe_convergence_3seed(
    dev: torch.device,
    corpus_dir: Optional[Path],
    seeds: Sequence[int] = (42, 777, 2026),
    steps: int = 400,
    bsz: int = 8,
    seq_len: int = 128,
    d: int = 384,
    n_heads: int = 6,
    num_iters: int = 24,
    vocab_cap: int = 16384,
    synthetic_selftest: bool = False,
    cuda_graphs: bool = False,
    progress_path: Optional[Path] = None,
) -> Dict[str, Any]:
    tr_stream, va_stream, v_eff, corpus_tag = load_or_build_disjoint_bpe_stream(corpus_dir, target_vocab_cap=vocab_cap, synthetic_selftest=synthetic_selftest)
    print("\n" + "=" * 108, flush=True)
    print(
        f"[BPE SUITE] corpus={corpus_tag} (train_toks={tr_stream.numel():,}, val_toks={va_stream.numel():,}) "
        f"| R={num_iters}, D={d}, H={n_heads}, B={bsz}, T={seq_len} (4x={4 * seq_len}), steps={steps}, seeds={list(seeds)}",
        flush=True,
    )
    print("=" * 108, flush=True)

    arms = [
        ("M0_Full_BPTT", "huginn_full"),
        ("M1_PyTorch_Checkpoint", "huginn_ckpt"),
        ("M2_Huginn_TruncBPTT_8", "huginn_trunc"),
        ("M3_RevNet_HalfSplit", "revnet_half"),
        ("M4a_RevMomLoop_UnitGain", "revmom_huginn_unit"),
        ("M4b_RevMomLoop_FreeAlpha", "revmom_huginn_free"),
    ]

    per_arm_runs: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arms}
    max_start = tr_stream.numel() - seq_len - 2

    for seed in seeds:
        torch.manual_seed(seed)
        ref_init = LoopedTransformerLM(
            vocab_size=v_eff,
            d=d,
            n_heads=n_heads,
            mode="huginn_full",
            num_iters=num_iters,
            max_len=4 * seq_len + 16,
            bpe_tied_scaling=True,
        )
        g_data = torch.Generator(device="cpu").manual_seed(seed * 1009 + 7)
        batch_starts = torch.randint(0, max_start, (steps, bsz), generator=g_data)

        for arm_name, mode_str in arms:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            torch.manual_seed(seed)
            model = LoopedTransformerLM(
                vocab_size=v_eff,
                d=d,
                n_heads=n_heads,
                mode=mode_str,
                num_iters=num_iters,
                trunc_k=8,
                max_len=4 * seq_len + 16,
                anchor_every=24,
                use_bf16=True,
                bpe_tied_scaling=True,
            ).to(dev)
            copy_shared_init(ref_init.to(dev), model)
            n_params = sum(p.numel() for p in model.parameters())

            opt = MuonAdamW(model, lr_adam=1.5e-3, lr_muon=0.02, wd=0.01)
            warmup = max(2, steps // 12)
            ar_t = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
            replay = None
            model.train()
            if cuda_graphs:
                if dev.type != "cuda":
                    raise ValueError("CUDA graphs require CUDA")
                first = tr_stream[batch_starts[0].unsqueeze(1) + ar_t].to(dev)
                replay = capture_training_pass(model, first, opt)
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            model.train()
            for st in range(steps):
                if st < warmup:
                    sc = float(st + 1) / float(warmup)
                else:
                    prog = float(st - warmup) / float(max(1, steps - warmup))
                    sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.set_scale(sc)

                offs = batch_starts[st].unsqueeze(1) + ar_t
                seq_b = tr_stream[offs].to(dev)
                if replay is None:
                    opt.zero_grad(set_to_none=True)
                    loss = model.forward_loss(seq_b[:, :-1], seq_b[:, 1:])
                    loss.backward()
                else:
                    loss = replay(seq_b)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            train_sec = round(time.perf_counter() - t0, 2)
            peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0

            ce_1x, ppl_1x = eval_bpe_ppl(model, va_stream, seq_len=seq_len, dev=dev)
            ce_4x, ppl_4x = eval_bpe_ppl(
                model, va_stream, seq_len=min(4 * seq_len, max(seq_len, (va_stream.numel() - 1) // 2)), dev=dev, max_batches=6
            )
            rec = {
                "seed": int(seed),
                "params": int(n_params),
                "val_ce_1x": ce_1x,
                "val_ppl_1x": ppl_1x,
                "val_ce_4x": ce_4x,
                "val_ppl_4x": ppl_4x,
                "peak_vram_mb": peak_mb,
                "train_sec": train_sec,
            }
            per_arm_runs[arm_name].append(rec)
            if progress_path is not None:
                progress_path.parent.mkdir(parents=True, exist_ok=True)
                partial = dict(complete=False, corpus=corpus_tag, seeds=list(seeds),
                               steps=steps, num_iters=num_iters, per_arm=per_arm_runs)
                tmp = progress_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(partial, indent=2, allow_nan=False) + "\n")
                tmp.replace(progress_path)
            print(
                f"  [seed={seed:4d}] {arm_name:<26s} | params={n_params / 1e6:5.2f}M | CE_1x={ce_1x:.4f} (PPL {ppl_1x:6.2f}) "
                f"| CE_4x={ce_4x:.4f} (PPL {ppl_4x:6.2f}) | VRAM={peak_mb:6.1f} MB | {train_sec:5.1f}s",
                flush=True,
            )
            del model, opt, loss, replay
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
        del ref_init

    summary: Dict[str, Any] = {}
    for arm_name, _ in arms:
        rs = per_arm_runs[arm_name]
        c1 = [r["val_ce_1x"] for r in rs]
        p1 = [r["val_ppl_1x"] for r in rs]
        c4 = [r["val_ce_4x"] for r in rs]
        p4 = [r["val_ppl_4x"] for r in rs]
        vm = [r["peak_vram_mb"] for r in rs]
        ts = [r["train_sec"] for r in rs]
        m_c1 = sum(c1) / len(c1)
        s_c1 = math.sqrt(sum((x - m_c1) ** 2 for x in c1) / max(1, len(c1)))
        summary[arm_name] = {
            "params": rs[0]["params"],
            "mean_ce_1x": round(m_c1, 4),
            "std_ce_1x": round(s_c1, 4),
            "mean_ppl_1x": round(sum(p1) / len(p1), 2),
            "mean_ce_4x": round(sum(c4) / len(c4), 4),
            "mean_ppl_4x": round(sum(p4) / len(p4), 2),
            "mean_peak_vram_mb": round(sum(vm) / len(vm), 1),
            "mean_train_sec": round(sum(ts) / len(ts), 2),
            "seeds": rs,
        }

    return {"corpus": corpus_tag, "vocab_size": v_eff, "num_iters": num_iters, "steps": steps, "summary": summary}


def main() -> None:
    p = argparse.ArgumentParser(description="RevMomLoop Checkpoint, Single-GPU OOM-Flex, and Real-BPE Suite")
    p.add_argument("--cpu-selftest", action="store_true", help="Fast <20s CPU-only verification of all 6 modes.")
    p.add_argument(
        "--corpus-dir",
        type=str,
        default="",
        help="Directory containing pre-tokenized BPE tensors (train_short.pt / train_long.pt).",
    )
    p.add_argument("--out-json", type=str, default="revmom_hardened_checkpoint_and_bpe_receipt.json")
    p.add_argument("--bpe-steps", type=int, default=400)
    args = p.parse_args()

    t_start = time.perf_counter()
    if args.cpu_selftest:
        dev = torch.device("cpu")
        verify_deep_grad_parity(dev, depths=(8, 24, 32))
        run_checkpoint_vs_revmom_table(
            dev, depths=(4, 8), bsz=2, seq_len=32, d=128, n_heads=4, vocab_size=512, anchor_every=4, label_tag="cpu_smoke"
        )
        bpe_res = run_bpe_convergence_3seed(
            dev, corpus_dir=None, seeds=(42,), steps=6, bsz=2, seq_len=32, d=128, n_heads=4, num_iters=6, vocab_cap=512, synthetic_selftest=True
        )
        c_full = bpe_res["summary"]["M0_Full_BPTT"]["mean_ce_1x"]
        c_ckpt = bpe_res["summary"]["M1_PyTorch_Checkpoint"]["mean_ce_1x"]
        assert abs(c_full - c_ckpt) < 1e-3, f"Checkpoint vs Full-BPTT drift: {c_full} vs {c_ckpt}"
        print(f"\n[CPU SELFTEST 100% PASS in {time.perf_counter() - t_start:.2f}s] (Full={c_full:.4f} == Ckpt={c_ckpt:.4f})", flush=True)
        return

    if not args.corpus_dir or not any((Path(args.corpus_dir) / n).is_file() for n in ("manifest.json", "train_short.pt")):
        p.error("Provide --corpus-dir or run reproduce_public_bpe.py. Synthetic data is limited to --cpu-selftest.")
    assert torch.cuda.is_available(), "CUDA GPU required for full VRAM & BPE benchmark (use --cpu-selftest on CPU)."
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)

    grad_parity = verify_deep_grad_parity(dev, depths=(24, 64, 128))
    table_paper = run_checkpoint_vs_revmom_table(
        dev, depths=(8, 16, 32, 64, 128), bsz=8, seq_len=256, d=384, n_heads=6, vocab_size=256, anchor_every=24,
        label_tag="paper_shape_B8_T256_D384"
    )
    table_flex = run_checkpoint_vs_revmom_table(
        dev, depths=(8, 16, 32, 64, 96, 128), bsz=6, seq_len=2048, d=1024, n_heads=16, vocab_size=32768, anchor_every=32,
        label_tag="single_gpu_flex_B6_T2048_D1024_V32768"
    )
    c_dir = Path(args.corpus_dir) if args.corpus_dir else None
    bpe_3seed = run_bpe_convergence_3seed(
        dev, corpus_dir=c_dir, seeds=(42, 777, 2026), steps=int(args.bpe_steps), bsz=8, seq_len=128, d=384, n_heads=6, num_iters=24, vocab_cap=16384
    )

    receipt = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": gpu_name,
        "deep_gradient_parity_R24_64_128": grad_parity,
        "upgrade1a_checkpoint_table_paper_shape": table_paper,
        "upgrade1b_48M_single_gpu_oom_flex": table_flex,
        "upgrade2b_real_bpe_3seed_convergence": bpe_3seed,
        "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL BENCHMARKS COMPLETE] Saved receipt -> {out_p} in {receipt['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
