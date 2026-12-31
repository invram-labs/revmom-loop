"""Start-marker replication with one rate drop at the 32-to-64 promotion.
See README.md for training, checkpoint checks and independent frozen evaluation.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path

import revmom_loop as rev
import torch
from torch import nn
from torch.nn import functional as F

TRAIN = (8, 16, 32, 64)
TEST = TRAIN + (128,)
LENGTHS = (4, 8, 16, 32, 64)
B = 64
# Permutations act on three objects. table[a,b] applies a, then b.
PERMS = list(itertools.permutations(range(3)))
TABLE = torch.tensor([[PERMS.index(tuple(b[i] for i in a)) for b in PERMS] for a in PERMS])


def streams(count, length, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 6, (count, length), generator=g)
    state = torch.zeros(count, dtype=torch.long)
    labels = []
    for op in ids.T:
        state = TABLE[state, op]
        labels.append(state)
    return ids, torch.stack(labels, dim=1)


class Tracker(nn.Module):
    def __init__(self, width=64, bf16=False, bos=False):
        super().__init__()
        self.embed = nn.Embedding(6, width)
        self.core = rev.RevMomLoopedBlock(
            width,
            2,
            num_iters=128,
            unit_gain=True,
            input_injection=True,
            loop_film=False,
            max_len=128 + int(bos),
            anchor_every=24,
            use_bf16=bf16,
        )
        self.norm = rev.RMSNorm(width)
        self.head = nn.Linear(width, 6, bias=False)

        # Allocate after all shared layers so initial weights remain paired.
        self.bos = nn.Parameter(torch.randn(1, 1, width)) if bos else None

    def inputs(self, ids):
        x = self.embed(ids)
        if self.bos is None:
            return x
        return torch.cat((self.bos.expand(ids.shape[0], -1, -1), x), dim=1)

    def read(self, x):
        if self.bos is not None:
            x = x[:, 1:]
        return self.head(self.norm(x))

    def roll(self, x0, steps, keep=None, taps=()):
        # Same update as revmom_forward_reference. Cut only the state history.
        # Embedding injection stays differentiable inside the final eight steps.
        c = self.core
        beta, alpha = c.get_beta_alpha()
        x, v = x0, torch.zeros_like(x0)
        cut = 0 if keep is None else max(0, steps - keep)
        outputs = {}
        gradients = torch.is_grad_enabled()
        for r in range(steps):
            if r == cut and cut:
                x, v = x.detach(), v.detach()
            with torch.set_grad_enabled(gradients and r >= cut):
                f = rev.compute_step_f(
                    x, x0, r, c.seq_cos, c.seq_sin, c.block, c.huginn_adapter, None, None, c.use_bf16
                )
                v = beta * v + alpha * f
                x = x + v
                if r + 1 in taps:
                    outputs[r + 1] = self.read(x)
        return outputs if taps else x

    def forward(self, ids, depth, method):
        x0 = self.inputs(ids)
        if method == "full":
            x = self.core(x0, depth)
        elif method == "trunc8":
            x = self.roll(x0, depth, keep=8)
        elif method == "reference":
            x = self.core.forward_reference(x0, depth)
        else:
            raise ValueError(method)
        return self.read(x)


def check(model, ids, targets, depth):
    # Actual task loss and trained weights, including gradients of the embedding.
    def get(method):
        out = model(ids, depth, method)
        loss = F.cross_entropy(out.flatten(0, 1), targets.flatten())
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        return out.detach(), torch.cat([g.reshape(-1).double() for g in grads])

    ref, gref = get("reference")
    y, g = get("full")
    with torch.no_grad():
        t = model(ids, depth, "trunc8")
    err = max((ref - y).abs().max().item(), (ref - t).abs().max().item())
    if err > 1e-5:
        raise RuntimeError(f"Forward mismatch: {err}")
    return dict(
        depth=depth,
        max_forward_error=err,
        relative_gradient_error=((g - gref).norm() / gref.norm().clamp_min(1e-30)).item(),
        cosine=F.cosine_similarity(gref, g, dim=0).item(),
    )


def emit(*msg):
    print(*msg, flush=True)


def snapshot(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def digest(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


class Engine:
    def __init__(self, model, method, graphs):
        self.m, self.arm, self.graphs = model, method, graphs
        self.params = list(model.parameters())
        self.cache = {}
        self.checks = []
        self.length = None

    def grad(self, x, y, r):
        self.m.zero_grad(set_to_none=True)
        logits = self.m(x, r, self.arm)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        return loss, [p.grad for p in self.params]

    def prepare(self, length, ids, labels):
        if length == self.length:
            return
        self.length = length
        self.cache.clear()
        if not self.graphs:
            return
        for r in TRAIN:
            a, b = ids[:B, :length].contiguous().clone(), labels[:B, :length].contiguous().clone()
            for _ in range(2):
                self.grad(a, b, r)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                loss, grads = self.grad(a, b, r)
            # Test both a new input and the second replay against eager gradients.
            for i in [1, 2]:
                a.copy_(ids[i * B : (i + 1) * B, :length])
                b.copy_(labels[i * B : (i + 1) * B, :length])
                graph.replay()
                eager, ref = self.grad(a, b, r)
                g = torch.cat([v.flatten() for v in grads]).double()
                gref = torch.cat([v.flatten() for v in ref]).double()
                rel = ((g - gref).norm() / gref.norm().clamp_min(1e-30)).item()
                if not math.isfinite(rel) or rel > 1.0e-5 or (loss - eager).abs().item() > 1e-5:
                    raise RuntimeError(f"Graph check failed: {length}, {r}, {rel}")
                self.checks.append([length, r, rel])
            self.cache[r] = (graph, a, b, loss, grads)
        emit(
            "Ready", self.arm, "length", length, "graph/eager max rel L2", max(z[2] for z in self.checks)
        )

    def update(self, x, y, r, opt, n):
        if n <= 201:
            opt.param_groups[0]["lr"] = 0.0015 * min(n / 200.0, 1.0)
        if self.graphs:
            cg, a, b, loss, grads = self.cache[r]
            a.copy_(x)
            b.copy_(y)
            cg.replay()
            for p, g in zip(self.params, grads):
                p.grad = g
        else:
            loss, _ = self.grad(x, y, r)
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        opt.step()
        return loss.detach(), norm.detach()


@torch.no_grad()
def accuracy(m, data, L, depths):
    x, y = data
    m.eval()
    results = []
    for start in range(0, len(x), B):
        z = m.roll(m.inputs(x[start : start + B, :L]), max(depths), taps=depths)
        pred = torch.stack([z[r].argmax(-1) for r in depths])
        results.append(pred.eq(y[start : start + B, :L]))
    m.train()
    return torch.cat(results, dim=1).cpu()


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def batch_group(seed, block):
    # Every arm receives the same random tapes and loop counts at a fixed step.
    rng = random.Random(2_000_003 * seed + block)
    depths = [r for _ in range(25) for r in rng.sample(TRAIN, 4)]
    ids, gold = streams(B * 100, 64, 1_000_003 * seed + block)
    return tuple(t.cuda() for t in (ids, gold)), depths


def run_one(seed, init, arm, cfg, dev, budget=None):
    model = Tracker(176, False, cfg.bos).cuda()
    model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01, fused=True)
    eng = Engine(model, arm, not cfg.eager)
    block = 0
    elapsed = 0.0
    n = 0
    tokens = 0
    level = 0
    counts = {k: 0 for k in TRAIN}
    records = []
    states = {}
    stats = {}
    limit = cfg.steps if budget is None else cfg.steps * 12
    resume = cfg.out / f"recovery_{seed}_{arm}.pt"
    recovery_steps = []
    previous_peak = 0.0
    if resume.exists():
        older = torch.load(resume, map_location="cpu", weights_only=True)
        assert older["seed"] == seed and older["arm"] == arm and older["budget"] == budget
        assert older["steps"] == cfg.steps and older["promoted_lr"] == cfg.promoted_lr
        model.load_state_dict(older["model"])
        opt.load_state_dict(older["optimizer"])
        block, elapsed, n, tokens, level, counts, records, states, stats, eng.checks, previous_peak = (
            older["progress"]
        )
        recovery_steps = older["recovery_steps"] + [n]
        emit("Recovery", seed, arm, n)
    torch.cuda.reset_peak_memory_stats()

    def log_state(name):
        states[name] = snapshot(model)
        stats[name] = dict(
            updates=n,
            train_seconds=elapsed,
            tokens=tokens,
            depth_counts=dict(counts),
            train_length=LENGTHS[level],
            peak_allocated_MiB=max(previous_peak, torch.cuda.max_memory_allocated() / 2**20),
            final_lr=opt.param_groups[0]["lr"],
            recovery_steps=list(recovery_steps),
            state_sha256=digest(states[name]),
        )
        emit(seed, name, stats[name])
        if cfg.weights:
            torch.save(states[name], cfg.out / f"weights_{seed}_{name}.pt")

    while n < limit:
        L = LENGTHS[level]
        if L == 64:
            opt.param_groups[0]["lr"] = cfg.promoted_lr
        (x, y), ds = batch_group(seed, block)
        eng.prepare(L, x, y)
        t0 = n
        for offset in range(0, 100, 4):
            if budget is not None and n >= cfg.steps and elapsed >= budget:
                break
            torch.cuda.synchronize()
            stamp = time.perf_counter()
            for j in range(offset, offset + 4):
                n += 1
                idx = slice(j * B, (j + 1) * B)
                loss, norm = eng.update(x[idx, :L], y[idx, :L], ds[j], opt, n)
                tokens += L * B
                counts[ds[j]] += 1
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - stamp
        if n == t0:
            break
        last_loss, gn = loss.item(), norm.item()
        if not (math.isfinite(last_loss) and math.isfinite(gn)):
            raise FloatingPointError((n, last_loss, gn))
        gate = None
        pos32 = None
        if n % 200 == 0:
            # Validation only uses a training depth. No R=128 data or metrics.
            correct = accuracy(model, dev, L, (64,))[0]
            gate = correct[:, -1].float().mean().item()
            if L >= 32:
                pos32 = correct[:, 31].float().mean().item()
        records.append(
            dict(
                update=n,
                length=L,
                seconds=elapsed,
                loss=last_loss,
                grad_norm=gn,
                validation_at_64=gate,
                validation_pos32=pos32,
                lr=opt.param_groups[0]["lr"],
            )
        )
        if gate is not None:
            emit(
                seed,
                arm,
                n,
                L,
                "validation",
                round(gate, 4),
                "train_s",
                round(elapsed, 2),
                "lr",
                opt.param_groups[0]["lr"],
                "p32",
                pos32,
            )
        if n == cfg.steps:
            log_state("full" if arm == "full" else "trunc_step")
        if gate is not None and gate >= 0.9 and level + 1 < len(LENGTHS):
            level += 1
        block += 1
        if budget is not None and n >= cfg.steps and elapsed >= budget:
            log_state("trunc_time")
            break
        if (n % 1000 == 0 or (L == 32 and LENGTHS[level] == 64)) and n < limit:
            progress = [
                block,
                elapsed,
                n,
                tokens,
                level,
                counts,
                records,
                states,
                stats,
                eng.checks,
                max(previous_peak, torch.cuda.max_memory_allocated() / 2**20),
            ]
            tmp = resume.with_suffix(".tmp")
            torch.save(
                dict(
                    seed=seed,
                    arm=arm,
                    steps=cfg.steps,
                    budget=budget,
                    promoted_lr=cfg.promoted_lr,
                    progress=progress,
                    model=snapshot(model),
                    optimizer=opt.state_dict(),
                    recovery_steps=recovery_steps,
                ),
                tmp,
            )
            tmp.replace(resume)
    if budget is not None and "trunc_time" not in states:
        raise RuntimeError("Could not match the training budget")
    return states, stats, records, eng.checks


def evaluate_frozen(cfg, seed, states, report):
    test = tuple(a.cuda() for a in streams(cfg.examples, 128, report["test_seed"]))
    masks = {}
    m = Tracker(176, False, cfg.bos).cuda()
    with (cfg.out / f"accuracy_{seed}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "loops", "horizon90"] + [f"h{i}" for i in range(1, 129)])
        for arm, weights in states.items():
            m.load_state_dict(weights)
            raw = accuracy(m, test, 128, TEST)
            masks[arm] = raw.to(torch.int8)
            for r, row in zip(TEST, raw.double().mean(1)):
                # Largest h for which every prefix 1..h is at least 90% correct.
                h = int((row >= 0.9).int().cumprod(0).sum())
                w.writerow([arm, r, h] + [round(v * 100, 6) for v in row.tolist()])
                emit(
                    seed,
                    arm,
                    r,
                    "H90",
                    h,
                    "H4/8/16/32/64/128",
                    [round(row[k - 1].item() * 100, 2) for k in LENGTHS + (128,)],
                )
            if arm == "full":
                report["after_freeze_parity"] = [
                    check(m, test[0][:4, :32], test[1][:4, :32], r) for r in (8, 64, 128)
                ]
    contrasts = {}
    for arm, mask in masks.items():
        gain = mask[-1] - mask[-2]
        contrasts[arm] = {}
        for length in LENGTHS + (128,):
            col = gain[:, length - 1].double() * 100
            contrasts[arm][length] = [col.mean().item(), col.std().item() / math.sqrt(len(col))]
    report["paired_128_minus_64_pp_mean_and_se"] = contrasts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 777, 2026])
    p.add_argument("--examples", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--promoted-lr", type=float, default=0.00015)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(weights=True, bos=True)
    p.add_argument("--eager", action="store_true")

    cfg = p.parse_args()
    if cfg.steps < 100 or cfg.steps % 100 or cfg.examples < 64 or not torch.cuda.is_available():
        p.error("Requires CUDA, updates divisible by 100 and at least 64 test sequences.")
    cfg.out.mkdir(parents=True, exist_ok=cfg.resume)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    dev = tuple(t.cuda() for t in streams(1024, 64, 774401))
    for seed in cfg.seeds:
        torch.manual_seed(seed)
        m = Tracker(176, False, cfg.bos)
        init = snapshot(m)
        report = dict(
            seed=seed,
            init_sha256=digest(init),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            parameters=sum(p.numel() for p in m.parameters()),
            config={**vars(cfg), "out": cfg.out.name},
            train_depths=TRAIN,
            validation_seed=774401,
            test_seed=8888403,
            training_dtype="FP32",
        )
        emit("Begin", seed, report["gpu"], report["parameters"])
        path = cfg.out / f"metrics_{seed}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            assert rec["init_sha256"] == report["init_sha256"] and cfg.steps == rec["config"]["steps"]
            assert (
                rec["config"]["promoted_lr"] == cfg.promoted_lr and rec["config"]["eager"] == cfg.eager
            )
            report = rec
        if "full_log" not in report:
            states, stats, history, checks = run_one(seed, init, "full", cfg, dev)
            report.update(full_log=history, full_graph_check=checks, arms=stats)
            save(report, path)
        if "trunc_log" not in report:
            _, stats, history, checks = run_one(
                seed, init, "trunc8", cfg, dev, report["arms"]["full"]["train_seconds"]
            )
            report["arms"].update(stats)
            report.update(trunc_log=history, trunc_graph_check=checks)
            save(report, path)
        emit("Frozen", seed)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
