"""Compare RevMomLoop with ordinary autograd for the same momentum recurrence.

Run with PyTorch and revmom_loop installed from
https://github.com/invram-labs/revmom-loop. This version uses one CUDA GPU.
    python check_precision.py

The shape, initialization, loss and gradient vector follow verify_deep_grad_parity
in reproduce_checkpoint_and_bpe.py. We vary the seed, the anchor interval and
whether the block uses BF16 autocast. Both paths keep the state in FP32.
K=0 is an intentional stress test that disables all intermediate anchors.
These are initialization checks, not training runs or GPU memory measurements.
"""

import revmom_loop as rev
import torch
from torch import nn
from torch.nn import functional as F


def compare(seed, bf16, unit_gain, intervals):
    torch.manual_seed(seed)
    batch, length, width, heads, depth = 2, 64, 192, 4, 128
    block = rev.SharedTransformerBlock(width, heads).cuda()
    injection = nn.Linear(2 * width, width, bias=False).cuda()
    beta = nn.Parameter(torch.full((width,), -0.4, device="cuda"))
    alpha = None if unit_gain else nn.Parameter(torch.full((width,), -0.8, device="cuda"))
    cos, sin = rev.build_std_rope(width // heads, length, torch.device("cuda"))
    x0 = torch.randn(batch, length, width, device="cuda", requires_grad=True)
    weights = (*block.parameters(), *injection.parameters())
    inputs = [x0, beta] + ([] if unit_gain else [alpha]) + list(weights)
    args = (x0, beta, alpha, cos, sin, depth, bf16, unit_gain)
    modules = (block, injection, None, None)

    def gradients(x, velocity):
        loss = x.square().mean() + 0.1 * velocity.square().mean()
        return torch.cat([g.flatten().double() for g in torch.autograd.grad(loss, inputs)])

    x_ref, v_ref = rev.revmom_forward_reference(*args, *modules)
    reference = gradients(x_ref, v_ref)
    for interval in intervals:
        x, v = rev.RevMomLoopFn.apply(*args, interval, *modules, *weights)
        result = gradients(x, v)
        max_diff = (x.detach() - x_ref.detach()).abs().max().item()
        rel = ((result - reference).norm() / reference.norm()).item()
        cosine = F.cosine_similarity(result, reference, dim=0).item()
        precision = "BF16" if bf16 else "FP32"
        mode = "unit" if unit_gain else "free"
        print(
            f"{seed:5d}  {mode:4s}  {precision}  {interval:2d}  {max_diff:10.3g}  "
            f"{rel:14.7g}  {cosine:.10f}",
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This check requires a CUDA GPU that supports BF16.")
    torch.set_float32_matmul_precision("highest")
    print(f"RevMomLoop {rev.__version__} | PyTorch {torch.__version__} | {torch.cuda.get_device_name()}")
    print("128 loops at initialization. K is the anchor interval. K=0 disables anchors.")
    print("max_dX is the maximum absolute final hidden-state difference.")
    print("Relative L2 and cosine compare the concatenated gradients including the input.")
    print(" seed  mode  math   K      max_dX     relative_L2  cosine")
    for seed in (2026, 42, 777):
        for unit_gain in (True, False):
            compare(seed, False, unit_gain, (24, 0))
            compare(seed, True, unit_gain, (24, 32))
