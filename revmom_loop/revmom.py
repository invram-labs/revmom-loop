"""Core RevMomLoop autograd operator and Looped Transformer modules.

Implements full-width momentum-reversible recurrent-depth unrolling:
    v_{r+1} = beta * v_r + alpha * F(x_r, x_0, r; theta)
    x_{r+1} = x_r + v_{r+1}

During the backward pass, pre-update states are reconstructed algebraically
from (x_{r+1}, v_{r+1}) without caching intermediate per-step activations:
    x_r = x_{r+1} - v_{r+1}
    v_r = (v_{r+1} - alpha * F(x_r, x_0, r; theta)) / beta

For very deep unrollings (R > K, default K = 24), sparse anchor pairs (x_r, v_r)
are stored every K steps so inverse-damping error amplification 1 / beta^K
remains bounded (<= 65.8 for beta >= 0.84, K = 24) while activation memory stays
independent of unroll depth within each K-step window.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

BETA_MIN: float = 0.84
BETA_MAX: float = 0.97
ANCHOR_EVERY: int = 24


def _get_amp_dtype(dev_type: str) -> torch.dtype:
    if dev_type == "cuda" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


class RMSNorm(nn.Module):
    """Standard Root-Mean-Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.w


def build_std_rope(
    head_dim: int, max_len: int, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute standard base-10000 Rotary Position Embedding cosine/sine tables."""
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_seq_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings across sequence dimension T for tensor [B, H, T, D_h]."""
    seq_len = x.shape[2]
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class FullAttnSubBlock(nn.Module):
    """Full-width causal multi-head self-attention sub-block with Pre-RMSNorm and RoPE."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        if d % n_heads != 0:
            raise ValueError(f"Model width d={d} must be divisible by n_heads={n_heads}")
        self.nh = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        qkv = self.qkv(self.n1(x)).view(bsz, seq_len, 3, self.nh, self.hd)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = apply_seq_rope(q, cos, sin)
        k = apply_seq_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(bsz, seq_len, d))


class FullSwiGLUSubBlock(nn.Module):
    """Full-width SwiGLU feed-forward sub-block with Pre-RMSNorm."""

    def __init__(self, d: int):
        super().__init__()
        self.n2 = RMSNorm(d)
        hidden = max(64, (int(d * 2.67) // 64) * 64)
        self.wg = nn.Linear(d, hidden, bias=False)
        self.wu = nn.Linear(d, hidden, bias=False)
        self.wd = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.n2(x)
        return self.wd(F.silu(self.wg(u)) * self.wu(u))


class WideSwiGLUSubBlock(nn.Module):
    """SwiGLU sub-block with explicit hidden width for iso-parameter D/2 split-channel baselines."""

    def __init__(self, d_in: int, hidden: int):
        super().__init__()
        self.n2 = RMSNorm(d_in)
        self.wg = nn.Linear(d_in, hidden, bias=False)
        self.wu = nn.Linear(d_in, hidden, bias=False)
        self.wd = nn.Linear(hidden, d_in, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.n2(x)
        return self.wd(F.silu(self.wg(u)) * self.wu(u))


class SharedTransformerBlock(nn.Module):
    """Intact full-width Pre-LN Transformer block returning residual increment F(u)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.attn = FullAttnSubBlock(d, n_heads)
        self.mlp = FullSwiGLUSubBlock(d)

    def delta(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a = self.attn(x, cos, sin)
        m = self.mlp(x + a)
        return a + m


def compute_step_f(
    x_fp32: torch.Tensor,
    x0_fp32: torch.Tensor,
    r: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    block: SharedTransformerBlock,
    huginn_adapter: Optional[nn.Linear],
    film_scale: Optional[torch.Tensor],
    film_shift: Optional[torch.Tensor],
    use_bf16: bool,
    anchor_every: int = ANCHOR_EVERY,
) -> torch.Tensor:
    """Evaluate shared block forcing F(x_r, x_0, r) in BF16/FP16/FP32 and return FP32 increment."""
    del anchor_every
    dev_type = x_fp32.device.type
    amp_enabled = bool(use_bf16 and dev_type in ("cuda", "cpu"))
    with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_enabled):
        u = x_fp32
        if huginn_adapter is not None:
            u = huginn_adapter(torch.cat([u, x0_fp32], dim=-1))
        if film_scale is not None and film_shift is not None:
            r_idx = min(r, film_scale.shape[0] - 1)
            u = u * (1.0 + film_scale[r_idx].view(1, 1, -1)) + film_shift[r_idx].view(1, 1, -1)
        f_val = block.delta(u, cos, sin)
    return f_val.float()


class RevMomLoopFn(torch.autograd.Function):
    """Exact O(1)-depth-memory full-width momentum-reversible autograd function."""

    @staticmethod
    def forward(
        ctx,
        x0: torch.Tensor,
        beta_raw: torch.Tensor,
        alpha_raw: Optional[torch.Tensor],
        seq_cos: torch.Tensor,
        seq_sin: torch.Tensor,
        num_iters: int,
        use_bf16: bool,
        unit_gain: bool,
        anchor_every: int,
        block: SharedTransformerBlock,
        huginn_adapter: Optional[nn.Linear],
        film_scale: Optional[torch.Tensor],
        film_shift: Optional[torch.Tensor],
        *params: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x0.detach().float()
        v = torch.zeros_like(x)
        x0_f = x0.detach().float()

        beta_1d = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(beta_raw.detach().float())
        beta = beta_1d.view(1, 1, -1)
        if unit_gain:
            alpha_1d = 1.0 - beta_1d
        else:
            if alpha_raw is None:
                raise ValueError("alpha_raw must be provided when unit_gain=False")
            alpha_1d = F.softplus(alpha_raw.detach().float())
        alpha = alpha_1d.view(1, 1, -1)

        anchors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for r in range(num_iters):
                if anchor_every > 0 and r > 0 and (r % anchor_every == 0):
                    anchors[r] = (x.clone(), v.clone())
                f_r = compute_step_f(
                    x, x0_f, r, seq_cos, seq_sin, block, huginn_adapter, film_scale, film_shift, use_bf16
                )
                v = beta * v + alpha * f_r
                x = x + v

        a_save = alpha_raw.detach() if alpha_raw is not None else torch.empty(0, device=x.device)
        ctx.save_for_backward(x.detach(), v.detach(), x0_f, beta_raw.detach(), a_save, seq_cos, seq_sin)
        ctx.anchors = anchors
        ctx.num_iters = num_iters
        ctx.use_bf16 = use_bf16
        ctx.unit_gain = unit_gain
        ctx.has_alpha_raw = alpha_raw is not None
        ctx.block = block
        ctx.huginn_adapter = huginn_adapter
        ctx.film_scale = film_scale
        ctx.film_shift = film_shift
        ctx.params = params
        return x, v

    @staticmethod
    def backward(ctx, gx_in: torch.Tensor, gv_in: Optional[torch.Tensor]):
        x_next, v_next, x0_f, beta_raw, alpha_raw, seq_cos, seq_sin = ctx.saved_tensors
        anchors = ctx.anchors
        num_iters = ctx.num_iters
        use_bf16 = ctx.use_bf16
        unit_gain = ctx.unit_gain
        has_alpha_raw = ctx.has_alpha_raw
        block = ctx.block
        huginn_adapter = ctx.huginn_adapter
        film_scale = ctx.film_scale
        film_shift = ctx.film_shift
        params = ctx.params

        gx = gx_in.float()
        gv = gv_in.float() if gv_in is not None else torch.zeros_like(gx)
        gx0_acc = torch.zeros_like(x0_f)

        sig_b = torch.sigmoid(beta_raw.float())
        beta_1d = BETA_MIN + (BETA_MAX - BETA_MIN) * sig_b
        dbeta_draw = (BETA_MAX - BETA_MIN) * sig_b * (1.0 - sig_b)
        beta = beta_1d.view(1, 1, -1)
        inv_beta = (1.0 / beta_1d).view(1, 1, -1)

        if unit_gain:
            alpha_1d = 1.0 - beta_1d
            dalpha_draw = None
        else:
            alpha_1d = F.softplus(alpha_raw.float())
            dalpha_draw = torch.sigmoid(alpha_raw.float())
        alpha = alpha_1d.view(1, 1, -1)

        g_beta_acc = torch.zeros_like(beta_1d)
        g_alpha_acc = torch.zeros_like(beta_1d)

        has_film = (film_scale is not None) and (film_shift is not None)
        p_list = list(params)
        p_grads = [torch.zeros_like(p) for p in p_list]
        g_fs = torch.zeros_like(film_scale) if has_film else None
        g_fb = torch.zeros_like(film_shift) if has_film else None

        x_cur = x_next
        v_cur = v_next

        for r in range(num_iters - 1, -1, -1):
            x_prev = (x_cur - v_cur).detach().requires_grad_(True)
            x0_req = x0_f.detach().requires_grad_(True)

            with torch.enable_grad():
                f_r = compute_step_f(
                    x_prev, x0_req, r, seq_cos, seq_sin, block, huginn_adapter, film_scale, film_shift, use_bf16
                )
                gv_tot = gv + gx
                gf = gv_tot * alpha

                if r in anchors:
                    _, v_prev = anchors[r]
                elif r == 0:
                    v_prev = torch.zeros_like(v_cur)
                else:
                    v_prev = (v_cur - alpha * f_r.detach()) * inv_beta

                inputs = [x_prev, x0_req] + p_list
                if has_film:
                    inputs.extend([film_scale, film_shift])
                grads = torch.autograd.grad(f_r, inputs, gf, allow_unused=True)

            dx_f = grads[0]
            dx0_f = grads[1]
            if dx0_f is not None:
                gx0_acc.add_(dx0_f)
            for i, g in enumerate(grads[2 : 2 + len(p_list)]):
                if g is not None:
                    p_grads[i].add_(g)
            if has_film:
                gfs_step, gfb_step = grads[-2], grads[-1]
                if gfs_step is not None:
                    g_fs.add_(gfs_step)
                if gfb_step is not None:
                    g_fb.add_(gfb_step)

            if unit_gain:
                g_beta_acc.add_((gv_tot * (v_prev - f_r.detach())).sum(dim=(0, 1)))
            else:
                g_beta_acc.add_((gv_tot * v_prev).sum(dim=(0, 1)))
                g_alpha_acc.add_((gv_tot * f_r.detach()).sum(dim=(0, 1)))

            gx = gx + (dx_f if dx_f is not None else 0.0)
            gv = gv_tot * beta

            if r in anchors:
                x_cur, v_cur = anchors[r]
            else:
                x_cur = x_prev.detach()
                v_cur = v_prev.detach()

        gx0_total = (gx + gx0_acc).to(x0_f.dtype)
        g_beta_raw = (g_beta_acc * dbeta_draw).to(beta_raw.dtype)
        g_alpha_raw = (
            (g_alpha_acc * dalpha_draw).to(alpha_raw.dtype) if (not unit_gain and has_alpha_raw) else None
        )

        return (
            gx0_total,
            g_beta_raw,
            g_alpha_raw,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            g_fs,
            g_fb,
            *p_grads,
        )


class HalfWidthRevNetStepFn(torch.autograd.Function):
    """Split-channel (D/2 + D/2) RevNet/Reformer reversible block baseline.

    Updates half-width partitions:
        y_1 = x_1 + Attn_{D/2}(x_2; x_0)
        y_2 = x_2 + MLP_{D/2}(y_1)
    Inverts in O(1) memory without storing per-step activations, but restricts
    attention and MLP conditioning width to D/2 channels per sub-block.
    """

    @staticmethod
    def forward(
        ctx,
        x0_full: torch.Tensor,
        seq_cos: torch.Tensor,
        seq_sin: torch.Tensor,
        num_iters: int,
        use_bf16: bool,
        attn_half: FullAttnSubBlock,
        mlp_half: nn.Module,
        in_adapter_half: Optional[nn.Linear],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        d_half = x0_full.shape[-1] // 2
        x1 = x0_full[..., :d_half].detach().float()
        x2 = x0_full[..., d_half:].detach().float()
        x0_f = x0_full.detach().float()
        dev_type = x1.device.type
        amp_en = bool(use_bf16 and dev_type in ("cuda", "cpu"))

        with torch.no_grad():
            for _ in range(num_iters):
                with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                    u2 = in_adapter_half(torch.cat([x2, x0_f], dim=-1)) if in_adapter_half is not None else x2
                    f_attn = attn_half(u2, seq_cos, seq_sin).float()
                y1 = x1 + f_attn
                with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                    g_mlp = mlp_half(y1).float()
                y2 = x2 + g_mlp
                x1, x2 = y1, y2

        out = torch.cat([x1, x2], dim=-1)
        ctx.save_for_backward(x1.detach(), x2.detach(), x0_f, seq_cos, seq_sin)
        ctx.num_iters = num_iters
        ctx.use_bf16 = use_bf16
        ctx.attn_half = attn_half
        ctx.mlp_half = mlp_half
        ctx.in_adapter_half = in_adapter_half
        ctx.params = params
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y1_cur, y2_cur, x0_f, seq_cos, seq_sin = ctx.saved_tensors
        d_half = y1_cur.shape[-1]
        gy1 = grad_out[..., :d_half].float()
        gy2 = grad_out[..., d_half:].float()
        gx0_acc = torch.zeros_like(x0_f)

        attn_half = ctx.attn_half
        mlp_half = ctx.mlp_half
        in_adapter_half = ctx.in_adapter_half
        p_list = list(ctx.params)
        p_grads = [torch.zeros_like(p) for p in p_list]

        attn_ps = list(attn_half.parameters()) + (
            list(in_adapter_half.parameters()) if in_adapter_half is not None else []
        )
        mlp_ps = list(mlp_half.parameters())
        n_attn_p = len(attn_ps)

        dev_type = y1_cur.device.type
        amp_en = bool(ctx.use_bf16 and dev_type in ("cuda", "cpu"))

        for _ in range(ctx.num_iters - 1, -1, -1):
            y1_req = y1_cur.detach().requires_grad_(True)
            with torch.enable_grad():
                with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                    g_val = mlp_half(y1_req).float()
                g_grads = torch.autograd.grad(g_val, [y1_req] + mlp_ps, gy2, allow_unused=True)

            x2_prev = (y2_cur - g_val.detach()).detach()
            gy1_tot = gy1 + (g_grads[0] if g_grads[0] is not None else 0.0)
            for idx_m, gm in enumerate(g_grads[1:]):
                if gm is not None:
                    p_grads[n_attn_p + idx_m].add_(gm)

            x2_req = x2_prev.requires_grad_(True)
            x0_req = x0_f.detach().requires_grad_(True)
            with torch.enable_grad():
                with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                    u2 = in_adapter_half(torch.cat([x2_req, x0_req], dim=-1)) if in_adapter_half is not None else x2_req
                    f_val = attn_half(u2, seq_cos, seq_sin).float()
                f_grads = torch.autograd.grad(f_val, [x2_req, x0_req] + attn_ps, gy1_tot, allow_unused=True)

            x1_prev = (y1_cur - f_val.detach()).detach()
            gx2_tot = gy2 + (f_grads[0] if f_grads[0] is not None else 0.0)
            if f_grads[1] is not None:
                gx0_acc.add_(f_grads[1])
            for idx_a, ga in enumerate(f_grads[2:]):
                if ga is not None:
                    p_grads[idx_a].add_(ga)

            y1_cur, y2_cur = x1_prev, x2_prev
            gy1, gy2 = gy1_tot, gx2_tot

        gx0_total = (torch.cat([gy1, gy2], dim=-1) + gx0_acc).to(grad_out.dtype)
        return (gx0_total, None, None, None, None, None, None, None, *p_grads)


def revmom_forward_reference(
    x0: torch.Tensor,
    beta_raw: torch.Tensor,
    alpha_raw: Optional[torch.Tensor],
    seq_cos: torch.Tensor,
    seq_sin: torch.Tensor,
    num_iters: int,
    use_bf16: bool,
    unit_gain: bool,
    block: SharedTransformerBlock,
    huginn_adapter: Optional[nn.Linear] = None,
    film_scale: Optional[torch.Tensor] = None,
    film_shift: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard O(R)-memory PyTorch autograd reference for exact gradient parity checks."""
    x = x0.float()
    v = torch.zeros_like(x)
    x0_f = x0.float()
    beta_1d = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(beta_raw.float())
    beta = beta_1d.view(1, 1, -1)
    if unit_gain:
        alpha_1d = 1.0 - beta_1d
    else:
        if alpha_raw is None:
            raise ValueError("alpha_raw must be provided when unit_gain=False")
        alpha_1d = F.softplus(alpha_raw.float())
    alpha = alpha_1d.view(1, 1, -1)

    for r in range(num_iters):
        f_r = compute_step_f(
            x, x0_f, r, seq_cos, seq_sin, block, huginn_adapter, film_scale, film_shift, use_bf16
        )
        v = beta * v + alpha * f_r
        x = x + v
    return x, v


class RevMomLoopedBlock(nn.Module):
    """Drop-in O(1)-activation-memory momentum-reversible looped Transformer core."""

    def __init__(
        self,
        d: int,
        n_heads: int,
        num_iters: int = 24,
        unit_gain: bool = True,
        input_injection: bool = False,
        loop_film: bool = False,
        max_len: int = 2048,
        anchor_every: int = ANCHOR_EVERY,
        use_bf16: bool = True,
        beta_init: float = 0.88,
        alpha_init: float = 0.35,
        aux_seed: int = 12345,
    ):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.num_iters = num_iters
        self.unit_gain = unit_gain
        self.anchor_every = anchor_every
        self.use_bf16 = use_bf16

        self.block = SharedTransformerBlock(d, n_heads)
        cos, sin = build_std_rope(d // n_heads, max_len)
        self.register_buffer("seq_cos", cos, persistent=False)
        self.register_buffer("seq_sin", sin, persistent=False)

        self.huginn_adapter: Optional[nn.Linear] = None
        if input_injection:
            g = torch.Generator(device="cpu").manual_seed(aux_seed)
            self.huginn_adapter = nn.Linear(2 * d, d, bias=False)
            with torch.no_grad():
                w = torch.zeros(d, 2 * d)
                w[:, :d] = torch.eye(d) * 0.90
                w[:, d:] = torch.eye(d) * 0.10 + torch.randn(d, d, generator=g) * 0.01
                self.huginn_adapter.weight.copy_(w)

        b_logit = math.log((beta_init - BETA_MIN) / (BETA_MAX - beta_init))
        self.beta_raw = nn.Parameter(torch.full((d,), b_logit))
        self.alpha_raw: Optional[nn.Parameter] = None
        if not unit_gain:
            a_logit = math.log(math.expm1(alpha_init))
            self.alpha_raw = nn.Parameter(torch.full((d,), a_logit))

        self.film_scale: Optional[nn.Parameter] = None
        self.film_shift: Optional[nn.Parameter] = None
        if loop_film:
            max_loops = max(64, num_iters)
            self.film_scale = nn.Parameter(torch.zeros(max_loops, d))
            self.film_shift = nn.Parameter(torch.zeros(max_loops, d))

    def get_beta_alpha(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return effective per-channel damping beta and step gain alpha."""
        beta = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(self.beta_raw.float())
        alpha = (1.0 - beta) if self.unit_gain else F.softplus(self.alpha_raw.float())
        return beta, alpha

    def _collect_loop_params(self) -> Tuple[nn.Parameter, ...]:
        ps = list(self.block.parameters())
        if self.huginn_adapter is not None:
            ps.extend(list(self.huginn_adapter.parameters()))
        return tuple(ps)

    def forward(self, x0: torch.Tensor, num_iters: Optional[int] = None) -> torch.Tensor:
        steps = num_iters if num_iters is not None else self.num_iters
        x_out, _ = RevMomLoopFn.apply(
            x0,
            self.beta_raw,
            self.alpha_raw,
            self.seq_cos,
            self.seq_sin,
            steps,
            self.use_bf16,
            self.unit_gain,
            self.anchor_every,
            self.block,
            self.huginn_adapter,
            self.film_scale,
            self.film_shift,
            *self._collect_loop_params(),
        )
        return x_out.to(x0.dtype)

    def forward_reference(self, x0: torch.Tensor, num_iters: Optional[int] = None) -> torch.Tensor:
        """Run standard O(R) PyTorch autograd for exact gradient equivalence testing."""
        steps = num_iters if num_iters is not None else self.num_iters
        x_out, _ = revmom_forward_reference(
            x0,
            self.beta_raw,
            self.alpha_raw,
            self.seq_cos,
            self.seq_sin,
            steps,
            self.use_bf16,
            self.unit_gain,
            self.block,
            self.huginn_adapter,
            self.film_scale,
            self.film_shift,
        )
        return x_out.to(x0.dtype)


class LoopedTransformerLM(nn.Module):
    """Unified Looped Transformer LM with identical FP32 residual streams across all baselines.

    Supported modes include:
      - `huginn_full` / `std_full`      : Standard O(R) Full-BPTT
      - `huginn_ckpt` / `std_ckpt`      : Per-step `torch.utils.checkpoint` (use_reentrant=False)
      - `huginn_trunc`                  : Huginn Truncated-BPTT (`trunc_k=8`)
      - `revnet_half`                   : Split-channel (`D/2 + D/2`) iso-parameter reversible block
      - `revmom_unit` / `revmom_huginn_unit` : RevMomLoop Unit-Gain (`alpha = 1 - beta`)
      - `revmom_free` / `revmom_huginn_free` : RevMomLoop Free-Alpha (`beta, alpha` learned)

    When `bpe_tied_scaling=True` (recommended for large BPE vocabularies V >= 4,096),
    initializes `emb.weight ~ N(0, 1/sqrt(d))` and computes `x0 = emb(idx) * sqrt(d)` so
    `||x0||_RMS ~ 1.0` stays matched to `||F(x_r)||_RMS` while keeping tied output logits
    `norm(x_R) @ emb.weight.T` at O(1) variance.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d: int = 384,
        n_heads: int = 6,
        mode: str = "revmom_huginn_free",
        num_iters: int = 24,
        trunc_k: int = 8,
        max_len: int = 1024,
        anchor_every: int = ANCHOR_EVERY,
        aux_seed: int = 12345,
        use_bf16: bool = True,
        bpe_tied_scaling: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_heads = n_heads
        self.mode = mode
        self.num_iters = num_iters
        self.trunc_k = trunc_k
        self.anchor_every = anchor_every
        self.use_bf16 = use_bf16
        self.unit_gain = "unit" in mode
        self.bpe_tied_scaling = bpe_tied_scaling

        self.emb = nn.Embedding(vocab_size, d)
        if bpe_tied_scaling:
            nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(float(d)))
            self.emb_scale = math.sqrt(float(d))
        else:
            self.emb_scale = 1.0

        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

        if mode == "revnet_half":
            if d % 2 != 0 or (n_heads // 2) < 1 or (d // 2) % (n_heads // 2) != 0:
                raise ValueError(f"revnet_half requires even d={d} and compatible n_heads={n_heads}")
            d_half = d // 2
            nh_half = max(1, n_heads // 2)
            cos, sin = build_std_rope(d_half // nh_half, max_len)
            self.register_buffer("seq_cos", cos, persistent=False)
            self.register_buffer("seq_sin", sin, persistent=False)

            self.attn_half: Optional[FullAttnSubBlock] = FullAttnSubBlock(d_half, nh_half)
            self.in_adapter_half: Optional[nn.Linear] = nn.Linear(d_half + d, d_half, bias=False)
            ref_full_ffn = max(64, (int(d * 2.67) // 64) * 64)
            target_core_params = (4 * d * d + 2 * d) + (3 * d * ref_full_ffn + d) + (2 * d * d)
            used_half = (
                sum(p.numel() for p in self.attn_half.parameters())
                + self.in_adapter_half.weight.numel()
                + d_half
            )
            rem_for_mlp = max(64 * 3 * d_half, target_core_params - used_half)
            mlp_h = max(64, ((rem_for_mlp // (3 * d_half)) // 32) * 32)
            self.mlp_half: Optional[WideSwiGLUSubBlock] = WideSwiGLUSubBlock(d_half, mlp_h)
            self.block: Optional[SharedTransformerBlock] = None
            self.huginn_adapter: Optional[nn.Linear] = None
        else:
            self.attn_half = None
            self.in_adapter_half = None
            self.mlp_half = None
            self.block = SharedTransformerBlock(d, n_heads)
            cos, sin = build_std_rope(d // n_heads, max_len)
            self.register_buffer("seq_cos", cos, persistent=False)
            self.register_buffer("seq_sin", sin, persistent=False)

            self.huginn_adapter = None
            if "huginn" in mode:
                g = torch.Generator(device="cpu").manual_seed(aux_seed)
                self.huginn_adapter = nn.Linear(2 * d, d, bias=False)
                with torch.no_grad():
                    w = torch.zeros(d, 2 * d)
                    w[:, :d] = torch.eye(d) * 0.90
                    w[:, d:] = torch.eye(d) * 0.10 + torch.randn(d, d, generator=g) * 0.01
                    self.huginn_adapter.weight.copy_(w)

        self.beta_raw: Optional[nn.Parameter] = None
        self.alpha_raw: Optional[nn.Parameter] = None
        if "revmom" in mode:
            b_init = math.log((0.88 - BETA_MIN) / (BETA_MAX - 0.88))
            self.beta_raw = nn.Parameter(torch.full((d,), b_init))
            if not self.unit_gain:
                a_init = math.log(math.expm1(0.35))
                self.alpha_raw = nn.Parameter(torch.full((d,), a_init))

        self.film_scale: Optional[nn.Parameter] = None
        self.film_shift: Optional[nn.Parameter] = None
        if "film" in mode:
            self.film_scale = nn.Parameter(torch.zeros(max(64, num_iters), d))
            self.film_shift = nn.Parameter(torch.zeros(max(64, num_iters), d))

    def _collect_loop_params(self) -> Tuple[nn.Parameter, ...]:
        if self.mode == "revnet_half":
            assert self.attn_half is not None and self.in_adapter_half is not None and self.mlp_half is not None
            return tuple(
                list(self.attn_half.parameters())
                + list(self.in_adapter_half.parameters())
                + list(self.mlp_half.parameters())
            )
        assert self.block is not None
        ps = list(self.block.parameters())
        if self.huginn_adapter is not None:
            ps.extend(list(self.huginn_adapter.parameters()))
        return tuple(ps)

    def forward_hidden(self, idx: torch.Tensor, num_iters: Optional[int] = None) -> torch.Tensor:
        steps = num_iters if num_iters is not None else self.num_iters
        x0 = self.emb(idx) * self.emb_scale

        if self.mode == "revnet_half":
            assert self.attn_half is not None and self.mlp_half is not None
            x = HalfWidthRevNetStepFn.apply(
                x0,
                self.seq_cos,
                self.seq_sin,
                steps,
                self.use_bf16,
                self.attn_half,
                self.mlp_half,
                self.in_adapter_half,
                *self._collect_loop_params(),
            )
            return self.norm(x.to(x0.dtype))

        assert self.block is not None
        if "revmom" in self.mode:
            assert self.beta_raw is not None
            x, _ = RevMomLoopFn.apply(
                x0,
                self.beta_raw,
                self.alpha_raw,
                self.seq_cos,
                self.seq_sin,
                steps,
                self.use_bf16,
                self.unit_gain,
                self.anchor_every,
                self.block,
                self.huginn_adapter,
                self.film_scale,
                self.film_shift,
                *self._collect_loop_params(),
            )
            return self.norm(x.to(x0.dtype))

        x = x0.float()
        x0_f = x0.float()
        f_scale = 2.9 if "gain3x" in self.mode else 1.0

        if "ckpt" in self.mode:
            def _ckpt_step(x_in: torch.Tensor, x0_in: torch.Tensor) -> torch.Tensor:
                f_r = compute_step_f(
                    x_in,
                    x0_in,
                    0,
                    self.seq_cos,
                    self.seq_sin,
                    self.block,  # type: ignore[arg-type]
                    self.huginn_adapter,
                    None,
                    None,
                    self.use_bf16,
                )
                return x_in + f_scale * f_r

            for _ in range(steps):
                if self.training and torch.is_grad_enabled():
                    x = torch_ckpt(_ckpt_step, x, x0_f, use_reentrant=False)
                else:
                    x = _ckpt_step(x, x0_f)
            return self.norm(x.to(x0.dtype))

        trunc_k = self.trunc_k if "trunc" in self.mode else steps
        no_grad_until = max(0, steps - trunc_k) if self.training else 0
        for r in range(steps):
            if r < no_grad_until:
                with torch.no_grad():
                    f_r = compute_step_f(
                        x,
                        x0_f,
                        r,
                        self.seq_cos,
                        self.seq_sin,
                        self.block,
                        self.huginn_adapter,
                        None,
                        None,
                        self.use_bf16,
                    )
                    x = x + f_scale * f_r
            else:
                if r == no_grad_until and no_grad_until > 0:
                    x = x.detach()
                f_r = compute_step_f(
                    x,
                    x0_f,
                    r,
                    self.seq_cos,
                    self.seq_sin,
                    self.block,
                    self.huginn_adapter,
                    None,
                    None,
                    self.use_bf16,
                )
                x = x + f_scale * f_r
        return self.norm(x.to(x0.dtype))

    def forward(self, idx: torch.Tensor, num_iters: Optional[int] = None) -> torch.Tensor:
        return self.head(self.forward_hidden(idx, num_iters=num_iters))

    def forward_loss(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        num_iters: Optional[int] = None,
        ce_chunk: int = 1024,
    ) -> torch.Tensor:
        """Compute cross-entropy loss with token chunking to avoid [B*T, V] FP32 logit spikes."""
        h = self.forward_hidden(idx, num_iters=num_iters)
        flat_h = h.reshape(-1, self.d)
        flat_t = targets.reshape(-1)
        n_tok = int(flat_h.shape[0])
        dev_type = flat_h.device.type
        amp_en = bool(self.use_bf16 and dev_type in ("cuda", "cpu"))
        if n_tok <= ce_chunk:
            with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                lg = self.head(flat_h)
            return F.cross_entropy(lg.float(), flat_t)

        losses: List[torch.Tensor] = []
        for s in range(0, n_tok, ce_chunk):
            e = min(n_tok, s + ce_chunk)

            def _ce_slice(hs: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
                with torch.amp.autocast(dev_type, dtype=_get_amp_dtype(dev_type), enabled=amp_en):
                    lgs = self.head(hs)
                return F.cross_entropy(lgs.float(), ts, reduction="sum")

            if self.training and torch.is_grad_enabled():
                losses.append(torch_ckpt(_ce_slice, flat_h[s:e], flat_t[s:e], use_reentrant=False))
            else:
                losses.append(_ce_slice(flat_h[s:e], flat_t[s:e]))
        return torch.stack(losses).sum() / float(n_tok)
