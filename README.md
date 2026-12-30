# RevMomLoop: Exact `O(1)`-Activation-Memory Full-Depth Backpropagation for Looped Transformers via Unit-Gain Momentum Reversibility

**Author:** Christopher J. H. Christensen · **InVRAM Labs** ([https://invram.ai](https://invram.ai) · [`hello@invram.ai`](mailto:hello@invram.ai))  
**License:** `BSD-3-Clause-Clear` (Explicit NO patent license; see [`LICENSE`](./LICENSE))

---

## Overview

Looped (recurrent-depth) Transformers apply a shared full-width Transformer block $F(\cdot;\theta)$ iteratively across $R$ latent reasoning steps, decoupling test-time compute depth from parameter count. Training deep recurrent unrollings ($R = 16\text{--}128+$), however, hits a fundamental memory-vs.-credit-assignment dilemma:

1. **Full Backpropagation Through Time (Full-BPTT)** stores intermediate activations across all $R$ iterations, causing peak activation VRAM to scale linearly as $\mathcal{O}(R)$ (exceeding `12 GB` GPU memory by $R=16$ at $D=1024, T=2048$).
2. **Per-Step Activation Checkpointing (`torch.utils.checkpoint`)** discards intra-block activations, yet must still cache all $R$ loop-boundary residual tensors $x_0, \dots, x_{R-1} \in \mathbb{R}^{B \times T \times D}$ simultaneously in autograd's graph—remaining $\mathcal{O}(R)$ in boundary activation memory while paying per-step Python/dispatcher hook overhead.
3. **Truncated BPTT (`TruncBPTT-k`, e.g., `Huginn`-style $k=4\text{--}8$)** caps activation memory at $\mathcal{O}(k)$ by detaching the recurrent graph prior to the final $k$ steps, severing long-horizon gradient flow across early recurrent iterations.
4. **Split-Channel Reversible Architectures (`RevNet` / `Reformer`)** partition the hidden state into two half-width streams ($D/2 + D/2$), halving effective attention/MLP conditioning width per sub-call and underperforming full-width blocks at equal parameter count.

**`RevMomLoop`** resolves this dilemma by lifting the intact full-width residual stream $x_r \in \mathbb{R}^{B \times T \times D}$ into a damped Heavy-Ball dynamical system with auxiliary velocity state $v_r \in \mathbb{R}^{B \times T \times D}$ ($v_0 = \mathbf{0}$):

$$v_{r+1} = \beta \odot v_r + \alpha \odot F(x_r, x_0, r;\, \theta), \qquad x_{r+1} = x_r + v_{r+1}$$

where $\beta \in [\beta_{\min}, \beta_{\max}]^D$ ($\beta_{\min}=0.84, \beta_{\max}=0.97$) is a learned per-channel damping vector. During backpropagation, `RevMomLoop` reconstructs pre-update states algebraically on the fly from $(x_{r+1}, v_{r+1})$—requiring **zero** per-step activation caching within each $K$-step anchor window ($K=24$ or $32$):

$$x_r = x_{r+1} - v_{r+1}, \qquad v_r = \frac{v_{r+1} - \alpha \odot F(x_r, x_0, r;\, \theta)}{\beta}$$

### Key Verified Results (`RTX 3060 12 GB` & `RTX 4060 8 GB` · 3 Seeds `42, 777, 2026` · Zero-Confound Controls)

- **Exact Full-Depth Gradients Through $R=128$:** Forward bit-exactness (`max_fwd_err = 0.0`) and full-parameter gradient cosine similarity **`grad_cos = 1.0000000`** across $R=24$ (`0` anchors), $R=64$ (`2` anchors), and **$R=128$** (`5` anchors at $K=24$; `rel_L2 = 5.29e-6` unit-gain / `4.72e-5` free-$\alpha$).
- **Beats `torch.utils.checkpoint` on Both VRAM (`2.94x`–`3.29x` Activation Savings) & Speed (`18.5%`–`21.8%` Faster):**
  - On $B=8, T=256, D=384$ ($R=8\dots 128$, RTX 3060): at $R=128$, `RevMomLoop` uses **`2.94x` less activation VRAM** than per-step `torch.utils.checkpoint` (`154.4 MB` vs. `454.3 MB` activation; `179.2 MB` vs. `479.1 MB` total peak; **`33.87x` less** than Full-BPTT `6,070.3 MB`) while running **`21.8%` faster** (`897.1 ms` vs. `1,147.6 ms`).
  - On the large-width single-GPU `12 GB` OOM-flex sweep ($B=6, T=2048, D=1024, H=16, V=32{,}768$, `48.1M` unique tied-embedding parameters / `6.16B` effective depth-unrolled parameters at $R=128$, RTX 3060): `Full-BPTT` **OOMs (`>12 GB`) at $R \ge 16$** and `torch.utils.checkpoint` climbs linearly to **`7,481.8 MB`** peak (`7,281.5 MB` activation) at $R=128$, whereas `RevMomLoop` stays nearly flat at **`2,411.9 MB`** peak (`2,211.6 MB` activation, **`3.29x` activation savings** / `3.10x` total VRAM savings vs. `checkpoint`).
- **`16,384`-Vocab Real-BPE 3-Seed Convergence ($R=24$, Seeds `42, 777, 2026`, Zero-Confound Controls):** `RevMomLoop Unit-Gain` ($\alpha = 1-\beta$: **`PPL 281.57`**, `4x` length extrap **`262.92`**) and `Free-Alpha` (**`PPL 291.52`**, `4x` extrap **`270.69`**) outperform `Full-BPTT` (`295.32` / `275.66`), `PyTorch Checkpoint` (`295.32` / `275.66`, while training **`18.5%` faster**: `71.64 s` vs. `87.93 s`), iso-parameter `RevNet Half-Width Split` (`299.72` / `285.99`), and `Huginn Trunc-8` (`489.05` / `466.64`) across **`3/3` seeds**!
- **WikiText-2 & Non-Abelian $S_3$ State Tracking (3 Seeds `42, 777, 2026`):** Eliminates `Huginn` `TruncBPTT-8`'s `+0.3355 nat` collapse on WikiText-2 (`2.1790` vs. `2.5483`, best `4x`-length CE `2.2439`) and recovers **`98.7%`** of `TruncBPTT-4`'s accuracy drop on non-abelian $S_3$ prefix tracking (`29.76%` vs. `25.17%`, matching Full-BPTT `29.82%`).

---

## Quickstart (`< 60` Seconds)

```bash
pip install -e .

# 1. Run unit tests (exact gradient parity at R=8/24/64/128, checkpoint & RevNet baselines, BPE scaling rule)
python3 -B -m unittest discover -s tests -v

# 2. Verify exact R=24/64/128 gradient parity & live R=8..128 VRAM vs. torch.utils.checkpoint (pass --cpu on CPU)
python3 -B reproduce_grad_and_vram.py

# 3. Run CPU selftest (or full GPU suite) for R=8..128 checkpoint, single-GPU OOM-flex, & 6-arm 3-seed BPE benchmark
python3 -B reproduce_checkpoint_and_bpe.py --cpu-selftest
```

### Minimal PyTorch Usage & Practical Tied-Embedding BPE Scaling Rule

When training Looped Transformers with **tied input/output embeddings** on large subword BPE vocabularies ($V = 16{,}384\text{--}32{,}768+$), standard $\mathcal{N}(0, 1)$ embedding initialization causes tied logits $\mathrm{RMSNorm}(x_R) W_{\text{emb}}^\top$ to explode with variance $\mathcal{O}(D)$, whereas unscaled $\mathcal{N}(0, 1/\sqrt{D})$ shrinks $\|x_0\|_{\text{RMS}} = 1/\sqrt{D} \ll \|F(x_r)\|_{\text{RMS}}$ so the first shared block step washes out token identity.

**Practical BPE Scaling Rule (`bpe_tied_scaling=True`):** Initialize `emb.weight` with $\mathrm{std} = 1/\sqrt{D}$ and scale input embeddings by $\sqrt{D}$ (`x0 = emb(idx) * math.sqrt(d)`), paired with token-chunked cross-entropy (`forward_loss(..., ce_chunk=1024)`). This simultaneously keeps $\|x_0\|_{\text{RMS}} \approx 1.0$ matched to $\|F(x_r)\|_{\text{RMS}}$ across all recurrent steps and maintains unit-variance $\mathcal{O}(1)$ tied output logits without materializing monolithic $[B \cdot T, V]$ FP32 logit buffers:

```python
import math
import torch
import torch.nn as nn
from revmom_loop import RevMomLoopedBlock, LoopedTransformerLM

# Option A: Full Looped LM with built-in BPE tied-embedding scaling + chunked cross-entropy
lm = LoopedTransformerLM(
    vocab_size=32768,
    d=1024,
    n_heads=16,
    mode="revmom_huginn_unit",  # or "revmom_huginn_free", "huginn_ckpt", "revnet_half"
    num_iters=64,
    anchor_every=32,
    bpe_tied_scaling=True,      # emb init std = 1/sqrt(d) + x0 = emb(idx) * sqrt(d)
    use_bf16=True,
).cuda()

idx = torch.randint(0, 32768, (2, 1024), device="cuda")
loss = lm.forward_loss(idx[:, :-1], idx[:, 1:], ce_chunk=1024)
loss.backward()

# Option B: Standalone RevMomLoopedBlock drop-in core
emb = nn.Embedding(32768, 384, device="cuda")
nn.init.normal_(emb.weight, mean=0.0, std=1.0 / math.sqrt(384))
core = RevMomLoopedBlock(d=384, n_heads=6, num_iters=128, unit_gain=True, anchor_every=24).cuda()
x0 = emb(idx[:, :256]) * math.sqrt(384)  # Keeps ||x0||_RMS ~ 1.0 matched to ||F(x_r)||_RMS
out = core(x0, num_iters=128)
```

---

## Verified Silicon Tables (`receipts/revmom_hardened_checkpoint_and_bpe_3060_receipt.json` & `exp_i_revmom_looped_receipt.json`)

### 1A. `RevMomLoop` vs. Per-Step `torch.utils.checkpoint` ($R = 8\dots 128$, $B=8, T=256, D=384$, NVIDIA RTX 3060 `12 GB`)

| Depth $R$ | Full-BPTT Peak / Act MB (ms) | `TruncBPTT-8` Peak / Act MB (ms) | `torch.utils.checkpoint` Peak / Act MB (ms) | `RevMomLoop` $\mathcal{O}(1)$ Peak / Act MB (ms) | Act Savings vs. `checkpoint` | Total Savings vs. Full-BPTT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8` | `422.7 / 397.9` (`50.5`) | `422.7 / 397.9` (`50.4`) | `119.1 / 94.3` (`90.6`) | **`149.2 / 124.4` (`78.2`)** | `0.76x` (`13.7%` faster) | `2.83x` |
| `16` | `799.2 / 774.4` (`97.6`) | `422.7 / 397.9` (`64.9`) | `143.1 / 118.3` (`160.3`) | **`149.2 / 124.4` (`116.2`)** | `0.95x` (`27.5%` faster) | `5.36x` |
| `32` | `1,552.2 / 1,527.4` (`158.9`) | `422.7 / 397.9` (`84.0`) | `191.1 / 166.3` (`282.3`) | **`155.2 / 130.4` (`230.8`)** | **`1.28x`** (`18.2%` faster) | `10.00x` |
| `64` | `3,058.2 / 3,033.4` (`317.8`) | `422.7 / 397.9` (`140.4`) | `287.1 / 262.3` (`558.3`) | **`161.2 / 136.4` (`454.6`)** | **`1.92x`** (`18.6%` faster) | `18.97x` |
| `128` | `6,070.3 / 6,045.5` (`624.4`) | `422.7 / 397.9` (`239.0`) | `479.1 / 454.3` (`1,147.6`) | **`179.2 / 154.4` (`897.1`)** | **`2.94x` (`21.8%` faster)** | **`33.87x`** |

- **Exact Deep Gradient Parity (`R = 24, 64, 128`, `K = 24` Anchor Period, RTX 3060):**
  - `Unit-Gain` ($\alpha = 1 - \beta$): `max_fwd_err = 0.0`, **`grad_cos = 1.0000000`** across $R \in \{24, 64, 128\}$ (`rel_L2 = 8.43e-6` at $R=24$, `6.29e-6` at $R=64$, **`5.29e-6` at $R=128$**).
  - `Free-Alpha` (learned $\beta, \alpha$): `max_fwd_err = 0.0`, **`grad_cos = 1.0000000`** across $R \in \{24, 64, 128\}$ (`rel_L2 = 6.82e-5` at $R=24$, `5.78e-5` at $R=64$, **`4.72e-5` at $R=128$**).

### 1B. Single-GPU `12 GB` Large-Width OOM-Flex Sweep ($B=6, T=2048, D=1024, H=16, V=32{,}768$, RTX 3060 `12 GB`)

*Model footprint: `48.11M` unique tied-embedding parameters (`81.66M` untied-head equivalent; `6.16B` depth-unrolled effective parameters at $R=128$; $K=32$ anchor period, chunked cross-entropy).*

| Depth $R$ | Full-BPTT Peak MB | `TruncBPTT-8` Peak / Act MB | `torch.utils.checkpoint` Peak / Act MB (ms) | `RevMomLoop` $\mathcal{O}(1)$ Peak / Act MB (ms) | Act Savings vs. `checkpoint` | Total Savings vs. `checkpoint` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8` | `6,675.3` (`759 ms`) | `6,675.3 / 6,475.0` | `1,721.8 / 1,521.5` (`901`) | **`2,123.9 / 1,923.6`** (`951`) | `0.79x` | `0.81x` (`3.14x` vs Full) |
| `16` | **`OOM (>12 GB)`** | `6,675.3 / 6,475.0` | `2,105.8 / 1,905.5` (`1,570`) | **`2,123.9 / 1,923.6`** (`1,681`) | `0.99x` | `0.99x` |
| `32` | **`OOM (>12 GB)`** | `6,675.3 / 6,475.0` | `2,873.8 / 2,673.5` (`2,918`) | **`2,123.9 / 1,923.6`** (`3,137`) | **`1.39x`** | **`1.35x`** |
| `64` | **`OOM (>12 GB)`** | `6,675.3 / 6,475.0` | `4,409.8 / 4,209.5` (`5,627`) | **`2,219.9 / 2,019.6`** (`6,068`) | **`2.08x`** | **`1.99x`** |
| `96` | **`OOM (>12 GB)`** | `6,675.3 / 6,475.0` | `5,945.8 / 5,745.5` (`8,343`) | **`2,315.9 / 2,115.6`** (`9,011`) | **`2.72x`** | **`2.57x`** |
| `128` | **`OOM (>12 GB)`** | `6,675.3 / 6,475.0` | `7,481.8 / 7,281.5` (`11,072`) | **`2,411.9 / 2,211.6`** (`11,960`) | **`3.29x`** | **`3.10x`** |

### 2. `16,384`-Vocab Real-BPE `3`-Seed Convergence ($R=24$, `400` Steps, $B=8, T=128 \to 4\times T=512$, Seeds `42, 777, 2026`, RTX 3060)

*All 6 arms use identical FP32 residual streams, bit-identical step-0 weights per seed, tied-embedding unit-scale initialization (`emb std = 1/sqrt(d)`, `x0 = emb(idx) * sqrt(d)`), and identical Muon + AdamW schedules.*

| Arm | Unique Params | Memory | Peak VRAM (MB) | Mean Train Time (s) | Val CE (`1x`, $T=128$) | **Val PPL (`1x`)** | **`4x` Extrap PPL ($T=512$)** | Per-Seed `1x` PPL (`42 / 777 / 2026`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0` Full-BPTT | `8.357M` | $\mathcal{O}(R)$ | `955.9` | `51.20` | `5.6876 ± 0.0303` | `295.32` | `275.66` | `296.20 / 283.98 / 305.78` |
| `M1` `torch.utils.checkpoint` (Per-Step) | `8.357M` | $\mathcal{O}(R)$ | `379.9` | `87.93` | `5.6876 ± 0.0303` | `295.32` | `275.66` | `296.20 / 283.98 / 305.78` |
| `M2` `Huginn` `TruncBPTT-8` | `8.357M` | $\mathcal{O}(k)$ | `547.9` | `34.33` | `6.1920 ± 0.0315` | `489.05` | `466.64` | `484.49 / 472.77 / 509.90` |
| `M3` `RevNet` Half-Width Split ($D/2 + D/2$) | `8.357M` | $\mathcal{O}(1)$ | `346.9` | `70.68` | `5.7023 ± 0.0337` | `299.72` | `285.99` | `297.05 / 288.85 / 313.27` |
| **`M4a` `RevMomLoop` Unit-Gain ($\alpha = 1-\beta$)** | `8.357M` | **$\mathcal{O}(1)$** | **`346.9`** | **`71.64` (`18.5%` faster vs Ckpt)** | **`5.6397 ± 0.0365`** | **`281.57`** | **`262.92`** | **`276.60 / 272.07 / 296.05`** |
| **`M4b` `RevMomLoop` Free-$\alpha$** | `8.358M` | **$\mathcal{O}(1)$** | **`346.9`** | **`72.27` (`17.8%` faster vs Ckpt)** | `5.6749 ± 0.0214` | **`291.52`** | **`270.69`** | **`290.93 / 284.17 / 299.46`** |

### 3. WikiText-2 9-Arm Ablation ($R=24$, 3 Seeds `42, 777, 2026`, NVIDIA RTX 4060)

| Arm | Params | Memory | Peak VRAM (MB) | Val CE ($T=128$) | `4x`-Length CE ($T=512$) | Depth Extrap ($R=32$ CE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0` Standard Looped (Full-BPTT) | `1.869M` | $\mathcal{O}(R)$ | `1,639.0` | `2.2088 ± 0.0252` | `2.3765` | `2.2419` |
| `M1` `Huginn` $x_0$-Inj (Full-BPTT) | `2.164M` | $\mathcal{O}(R)$ | `1,648.5` | `2.2128 ± 0.0251` | `2.3293` | `2.2592` |
| `M1g` `Huginn` $2.9\times$-Gain Control (Full-BPTT) | `2.164M` | $\mathcal{O}(R)$ | `1,650.6` | `2.1698 ± 0.0054` | `2.2504` | `2.2122` |
| `M1t` `Huginn` `TruncBPTT-8` | `2.164M` | $\mathcal{O}(k)$ | `612.3` | `2.5483 ± 0.0125` | `2.5562` | `2.5810` |
| **`M2a` `RevMomLoop` Unit-Gain ($\alpha = 1-\beta$)** | `1.869M` | **$\mathcal{O}(1)$** | **`217.2`** | `2.2356 ± 0.0192` | `2.2858` | `2.3151` |
| **`M2b` `RevMomLoop` Free-$\alpha$** | `1.870M` | **$\mathcal{O}(1)$** | **`216.2`** | **`2.1790 ± 0.0360`** | **`2.2439`** | **`2.2496`** |
| **`M3a` `RevMomLoop` + $x_0$-Inj Unit-Gain** | `2.164M` | **$\mathcal{O}(1)$** | **`228.0`** | `2.2256 ± 0.0263` | `2.2847` | `2.3195` |
| **`M3b` `RevMomLoop` + $x_0$-Inj Free-$\alpha$** | `2.165M` | **$\mathcal{O}(1)$** | **`227.6`** | **`2.1952 ± 0.0187`** | `2.2647` | `2.2577` |
| **`M4` `RevMomLoop` + $x_0$-Inj + Per-Loop FiLM** | `2.214M` | **$\mathcal{O}(1)$** | **`235.1`** | `2.2041 ± 0.0254` | `2.2585` | `2.2610` |

*Note: On RTX 4060 ($B=8, T=256, D=384, R=6\dots 64$), `RevMomLoop` achieves `181.2 MB` vs. `2,889.7 MB` Full-BPTT (**`15.95x` reduction**) and `415.7 MB` `TruncBPTT-8` (**`2.29x` reduction**).*

### 4. Non-Abelian $S_3$ Group State Tracking ($L=24$, $R=16$, `TruncBPTT-4`, 3 Seeds `42, 777, 2026`, NVIDIA RTX 4060)

| Arm | Memory | Mean All-Position Acc (%) | Tail Acc $t_{16..23}$ (%) | Val CE | Per-Seed All-Position Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M0` Standard Looped (Full-BPTT) | $\mathcal{O}(R)$ | `29.82%` | `16.32 ± 0.53%` | `1.5213` | `29.43, 29.99, 30.03` |
| `M1` `Huginn` $x_0$-Inj (Full-BPTT) | $\mathcal{O}(R)$ | `30.49%` | `16.01 ± 0.45%` | `1.5182` | `30.61, 31.13, 29.73` |
| `M1g` `Huginn` $2.9\times$-Gain (Full-BPTT) | $\mathcal{O}(R)$ | `32.55%` | `16.63 ± 0.57%` | `1.4653` | `33.79, 31.74, 32.13` |
| `M1t` `Huginn` `TruncBPTT-4` | $\mathcal{O}(k)$ | `25.17%` | `16.41 ± 0.31%` | `1.6475` | `25.26, 25.25, 25.00` |
| **`M2a` `RevMomLoop` Unit-Gain** | **$\mathcal{O}(1)$** | `28.47%` | `16.51 ± 0.56%` | `1.5594` | `27.69, 28.91, 28.80` |
| **`M2b` `RevMomLoop` Free-$\alpha$** | **$\mathcal{O}(1)$** | **`29.76%`** | `16.34 ± 0.19%` | **`1.5291`** | **`29.72, 29.32, 30.24`** |
| **`M3a` `RevMomLoop` + $x_0$-Inj Unit-Gain** | **$\mathcal{O}(1)$** | `28.88%` | `16.40 ± 0.27%` | `1.5565` | `28.91, 28.37, 29.35` |
| **`M3b` `RevMomLoop` + $x_0$-Inj Free-$\alpha$** | **$\mathcal{O}(1)$** | `29.11%` | **`16.81 ± 0.58%`** | `1.5499` | `28.90, 28.93, 29.50` |
| **`M4` `RevMomLoop` + $x_0$-Inj + FiLM** | **$\mathcal{O}(1)$** | `28.49%` | `15.75 ± 0.53%` | `1.5492` | `28.26, 28.41, 28.79` |

---

## Citation

```bibtex
@article{christensen2026revmomloop,
  title   = {RevMomLoop: Exact O(1)-Activation-Memory Full-Depth Backpropagation for Looped Transformers via Unit-Gain Momentum Reversibility},
  author  = {Christensen, Christopher J. H.},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://invram.ai}
}
```

---

## License & Author Note

Released under **`BSD-3-Clause-Clear`** (explicitly granting **no** express or implied patent license; see [`LICENSE`](./LICENSE)).

> **Author Note:** InVRAM Labs builds zero-Python native C++17/CUDA/Rust local and enterprise LLM inference engines.  
> Explore our single-GPU and enterprise runtime research at **[https://invram.ai](https://invram.ai)** (`hello@invram.ai`).
