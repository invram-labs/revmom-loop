"""Matched checkpointing benchmarks at fixed model shape, precision and data.

The Euler and momentum families have different forward rules. Within a family
only the activation-saving scheme changes. The per-step and nested schedules
checkpoint single steps. Segmented replay builds ordinary local graphs.
"""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from revmom_loop import BETA_MAX, BETA_MIN, LoopedTransformerLM, compute_step_f
from torch.utils.checkpoint import checkpoint


class BenchLM(LoopedTransformerLM):
    def __init__(self, family, schedule, **kw):
        mode = "huginn_full" if family == "euler" else "revmom_huginn_free"
        super().__init__(mode=mode, **kw)
        self.family = family
        self.schedule = schedule

    def forward_hidden(self, idx, num_iters=None):
        R = self.num_iters if num_iters is None else num_iters
        if self.schedule == "reverse":
            if self.family != "momentum":
                raise ValueError("Inversion requires momentum")
            return super().forward_hidden(idx, R)
        x0 = self.emb(idx) * self.emb_scale
        if self.family == "momentum":
            beta = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(self.beta_raw.float())
            alpha = torch.nn.functional.softplus(self.alpha_raw.float())
            state = (x0.float(), torch.zeros_like(x0).float())
        else:
            state = (x0.float(),)

        # These blocks have no stochastic layers. Avoid unnecessary RNG snapshots.
        def step(*s):
            f = compute_step_f(
                s[0],
                x0,
                0,
                self.seq_cos,
                self.seq_sin,
                self.block,
                self.huginn_adapter,
                None,
                None,
                self.use_bf16,
            )
            if self.family == "euler":
                return (s[0] + f,)
            v = beta * s[1] + alpha * f
            return s[0] + v, v

        def segment(count, *s):
            for _ in range(count):
                if self.schedule in ("nested", "step"):
                    s = checkpoint(step, *s, use_reentrant=False, preserve_rng_state=False)
                else:
                    s = step(*s)
            return s

        if self.schedule in ("nested", "segment"):
            width = math.ceil(math.sqrt(R))
            for start in range(0, R, width):
                # Passing the count explicitly handles a shorter final segment.
                state = checkpoint(
                    segment, min(width, R - start), *state, use_reentrant=False, preserve_rng_state=False
                )
        elif self.schedule in ("plain", "step"):
            state = segment(R, *state)
        else:
            raise ValueError(self.schedule)
        return self.norm(state[0].to(x0.dtype))


def bench(family, schedule, r, shape, seed, device, repeats):
    gpu = device.type == "cuda"
    torch.manual_seed(seed)
    b, t, d, h, v, k = shape
    model = BenchLM(
        family,
        schedule,
        vocab_size=v,
        d=d,
        n_heads=h,
        num_iters=r,
        max_len=max(1024, t + 16),
        bpe_tied_scaling=True,
        use_bf16=gpu,
        anchor_every=k,
    ).to(device)
    g = torch.Generator().manual_seed(seed + 101)
    x, y = [torch.randint(0, v, (b, t), generator=g).to(device) for _ in range(2)]
    calls = []

    def track(*_):
        calls.append(1)

    hook = model.block.attn.register_forward_pre_hook(track)
    loss = model.forward_loss(x, y)
    forward = len(calls)
    loss.backward()
    hook.remove()
    value = loss.item()
    del loss
    if not math.isfinite(value) or forward != r:
        raise RuntimeError((family, schedule, r, value, forward))
    ms = []
    peaks = []
    dynamic = []
    for _ in range(repeats):
        model.zero_grad(set_to_none=True)
        if gpu:
            torch.cuda.synchronize()
            start_memory = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss = model.forward_loss(x, y)
        loss.backward()
        if gpu:
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - start) * 1000.0)
        if gpu:
            peaks.append(torch.cuda.max_memory_allocated() / 2**20)
            dynamic.append(peaks[-1] - start_memory / 2**20)
        del loss
    return dict(
        family=family,
        schedule=schedule,
        depth=r,
        segment_size=math.ceil(math.sqrt(r)) if schedule in ("segment", "nested") else None,
        warmup_loss=value,
        forward_calls=forward,
        backward_block_entries=len(calls) - forward,
        ms=ms,
        median_ms=statistics.median(ms),
        peak_MiB=max(peaks, default=None),
        incremental_MiB=max(dynamic, default=None),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--large", action="store_true")
    p.add_argument("--depths", nargs="+", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.cpu_smoke and args.large:
        p.error("Choose only one size")
    if not args.cpu_smoke and not torch.cuda.is_available():
        p.error("Use --cpu-smoke on CPU")
    device = torch.device("cpu" if args.cpu_smoke else "cuda")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        p.error("BF16 support required")
    shape = (6, 2048, 1024, 16, 32768, 32) if args.large else (8, 256, 384, 6, 256, 24)
    if args.cpu_smoke:
        shape = (2, 16, 64, 2, 64, 4)
    depths = args.depths or ([7, 13] if args.cpu_smoke else [8, 16, 32, 64, 128])
    repeats = 1 if args.cpu_smoke else args.repeats
    if min(depths) < 1 or repeats < 1:
        p.error("Depths and repeats must be positive")
    report = dict(
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=torch.__version__,
        shape=dict(zip(("B", "T", "D", "H", "V", "K"), shape)),
        seed=2026,
        precision="FP32" if args.cpu_smoke else "BF16 blocks, FP32 states",
        repeats=repeats,
        rows=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for r in depths:
        for family in ["euler", "momentum"]:
            ref = None
            for name in ["step", "segment", "nested"] + (["reverse"] if family == "momentum" else []):
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                try:
                    row = bench(family, name, r, shape, 2026, device, repeats)
                    if ref is None:
                        ref = row["warmup_loss"]
                    if abs(row["warmup_loss"] - ref) > 1e-5:
                        raise RuntimeError(f"Forward mismatch in {family}/{name} at R={r}")
                except torch.cuda.OutOfMemoryError:
                    row = dict(family=family, schedule=name, depth=r, status="OOM")
                report["rows"].append(row)
                print(
                    r,
                    family,
                    name,
                    row.get("backward_block_entries"),
                    row.get("peak_MiB"),
                    row.get("median_ms", row.get("status")),
                    flush=True,
                )
                args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
