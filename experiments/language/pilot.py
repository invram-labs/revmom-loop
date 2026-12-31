"""Matched momentum LM pilot. Train and freeze all methods before held-out scoring."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
import revmom_loop as rev
from revmom_loop.revmom import BETA_MIN, BETA_MAX

TRAIN = (8, 16, 32, 64)
TEST = TRAIN + (128,)
T = 128
B = 8
STEPS = 5000
RATE = 0.0006
WARMUP = 200
DEPTH_INTERVAL = 24
ORDER = ("reversible", "reference", "trunc8")
SNAPS = ("reversible", "reference", "trunc8_step", "trunc8_time")


def log(*args):
    print(time.strftime("%T"), *args, flush=True)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def store(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def get_ids(d, key):
    meta = json.loads((d / "data.json").read_text())
    ids = torch.load(d / (key + ".pt"), weights_only=True, map_location="cpu").long()
    assert ids.numel() == meta[key]["ids"] and tensor_hash(ids) == meta[key]["sha256"]
    assert ids.min() >= 0 and ids.max() < 16384
    return ids


def make(seed):
    torch.manual_seed(seed)
    model = rev.LoopedTransformerLM(
        vocab_size=16384,
        d=384,
        n_heads=6,
        mode="revmom_huginn_unit",
        num_iters=64,
        max_len=128,
        anchor_every=DEPTH_INTERVAL,
        use_bf16=False,
        bpe_tied_scaling=True,
    )
    return model


def run_steps(m, idx, r, arm, taps=()):
    """Identical forward rule. Only trunc8 cuts both recurrent states before the suffix."""
    x0 = m.emb(idx) * m.emb_scale
    if arm == "reference":
        x, _ = rev.revmom_forward_reference(
            x0, m.beta_raw, None, m.seq_cos, m.seq_sin, r, False, True, m.block, m.huginn_adapter
        )
        return m.norm(x)
    if arm == "reversible":
        return m.forward_hidden(idx, r)
    if arm not in ("trunc8", "tapped"):
        raise ValueError(arm)
    x = x0
    v = torch.zeros_like(x)
    beta = (BETA_MIN + (BETA_MAX - BETA_MIN) * torch.sigmoid(m.beta_raw)).view(1, 1, -1)
    alpha = 1 - beta
    cut = max(0, r - 8) if arm == "trunc8" else 0
    enabled = torch.is_grad_enabled()
    answers = {}
    for j in range(r):
        if j == cut and cut:
            x, v = x.detach(), v.detach()
        with torch.set_grad_enabled(enabled and j >= cut):
            f = rev.compute_step_f(
                x, x0, j, m.seq_cos, m.seq_sin, m.block, m.huginn_adapter, None, None, False
            )
            v = beta * v + alpha * f
            x = x + v
            if j + 1 in taps:
                answers[j + 1] = m.norm(x)
    return answers if taps else m.norm(x)


def loss(m, z, r, arm):
    h = run_steps(m, z[:, :-1], r, arm)
    return F.cross_entropy(m.head(h.reshape(-1, m.d)), z[:, 1:].reshape(-1))


def gradients(m, z, r, arm):
    m.zero_grad(set_to_none=True)
    val = loss(m, z, r, arm)
    val.backward()
    return val.detach(), tuple(p.grad for p in m.parameters())


def compare(g, h):
    # Accumulate each parameter separately to cap peak temporary memory.
    dot = torch.zeros((), device=g[0].device, dtype=torch.float64)
    aa = dot.clone()
    bb = dot.clone()
    dd = dot.clone()
    for x, y in zip(g, h, strict=True):
        a, b = x.double(), y.double()
        aa += a.square().sum()
        bb += b.square().sum()
        dot += (a * b).sum()
        dd += (a - b).square().sum()
    rel = (dd / bb.clamp_min(1e-60)).sqrt().item()
    cosine = (dot / (aa * bb).clamp_min(1e-60).sqrt()).item()
    assert math.isfinite(rel) and math.isfinite(cosine)
    return rel, cosine


def probe(m, z, r):
    with torch.no_grad():
        a = run_steps(m, z[:, :-1], r, "reference")
        diff = max(
            (a - run_steps(m, z[:, :-1], r, k)).abs().max().item()
            for k in ("reversible", "trunc8", "tapped")
        )
    y0, g0 = gradients(m, z, r, "reference")
    y1, g1 = gradients(m, z, r, "reversible")
    rel, cos = compare(g1, g0)
    out = dict(
        loops=r, max_hidden_error=diff, ce_abs=abs(y0.item() - y1.item()), relative_l2=rel, cosine=cos
    )
    if r == 8:
        _, g = gradients(m, z, r, "trunc8")
        out["trunc8_relative_l2"] = compare(g, g0)[0]
        assert out["trunc8_relative_l2"] < 1e-5
    assert diff <= 1e-5 and out["ce_abs"] <= 1e-5
    m.zero_grad(set_to_none=True)
    return out


def sequence(seed, tr, n):
    assert n % 4 == 0
    rng = random.Random(seed * 31337 + 179)
    depths = [r for _ in range(n // 4) for r in rng.sample(TRAIN, 4)]
    starts = torch.randint(
        0, len(tr) - T, (n, B), generator=torch.Generator().manual_seed(seed * 1009 + 7)
    )
    return depths, starts


def capture(m, batch, r, arm):
    static = batch.clone()
    for _ in range(2):
        gradients(m, static, r, arm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        val, grads = gradients(m, static, r, arm)
    checks = []
    for shift in [1, 2]:
        static.copy_(batch.roll(shifts=shift, dims=1))
        graph.replay()
        eager, expected = gradients(m, static, r, arm)
        rel, _ = compare(grads, expected)
        if abs(val.item() - eager.item()) > 1e-5 or rel > 1e-5:
            raise RuntimeError(f"Graph mismatch at {r} loops: {rel}")
        checks.append(rel)
    m.zero_grad(set_to_none=True)
    return (graph, static, val, grads), checks


def inspect_hardware(expected):
    if not __debug__ or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one CUDA device and leave Python assertions enabled.")
    name = torch.cuda.get_device_name()
    if expected and expected not in name:
        raise RuntimeError(f"Unexpected device: {name}")
    return dict(
        device=name,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        vram_MiB=torch.cuda.get_device_properties(0).total_memory / 2**20,
    )


def make_batch(tr, starts):
    return tr[starts[:, :, None] + torch.arange(T + 1, device=tr.device)].contiguous()


def precheck(config):
    hw = inspect_hardware(config.device)
    tr = get_ids(config.data, "train")
    m = make(config.seed).cuda()
    _, starts = sequence(config.seed, tr, 8)
    bs = make_batch(tr, starts).cuda()
    log(hw, "parameters", sum(p.numel() for p in m.parameters()))
    tests = []
    for r in (8, 64):
        check = probe(m, bs[0], r)
        log("pretrain probe", check)
        tests.append(check)
        assert check["relative_l2"] < 0.01 and check["cosine"] > 0.999
    return tests


def read(path):
    return json.loads(path.read_text())


def train_arm(cfg, meta, arm):
    folder = cfg.out
    budget = meta["frozen"]["reversible"]["seconds"] if arm == "trunc8" else None
    max_n = STEPS if budget is None else STEPS * 8
    dev = torch.device("cuda")
    params_path = folder / ("resume_" + arm + ".pt")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = make(cfg.seed)
    assert state_hash(model.state_dict()) == meta["initial_sha256"]
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    tr = get_ids(cfg.data, "train").cuda()
    ds, offsets = sequence(cfg.seed, tr, max_n)
    assert offsets[:STEPS].shape == (STEPS, B)
    assert tensor_hash(offsets[:STEPS]) == meta["first_5000_batch_sha256"]
    assert hashlib.sha256(bytes(ds[:STEPS])).hexdigest() == meta["first_5000_depth_sha256"]
    offs = offsets.cuda()
    n = 0
    elapsed = 0.0
    history = []
    recoveries = []
    graph_tests = []
    peak = 0.0
    frozen = {}
    if params_path.exists():
        if not cfg.resume:
            raise RuntimeError("Pass --resume to continue")
        chk = torch.load(params_path, weights_only=True, map_location="cpu")
        assert chk["seed"] == cfg.seed and chk["arm"] == arm and chk["budget"] == budget
        model.load_state_dict(chk["model"])
        opt.load_state_dict(chk["optimizer"])
        n, elapsed, history, graph_tests, peak, frozen, recoveries = chk["progress"]
        recoveries.append(n)
        del chk
        log("restoring", arm, n)
    log("preparing graphs", arm, "budget", budget)
    gcache = {}
    for k, r in enumerate(reversed(TRAIN)):
        gcache[r], errs = capture(model, make_batch(tr, offs[k : k + 1])[0], r, arm)
        graph_tests.append(dict(loops=r, errors=errs))
        log("graph", arm, r, "max_gradient_rel_l2", max(errs))
    torch.cuda.synchronize()
    params = list(model.parameters())

    def freeze(label):
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        store(folder / (label + ".pt"), state)
        frozen[label] = dict(
            updates=n,
            tokens=n * T * B,
            seconds=elapsed,
            state_sha256=state_hash(state),
            depths={str(q): ds[:n].count(q) for q in TRAIN},
            peak_MiB=peak,
            restarted_at=list(recoveries),
        )
        log("frozen", label, n, round(elapsed, 3), "peak MiB", round(peak, 1))

    first = time.perf_counter()
    while n < max_n:
        start = n
        lim = min(start + 100, max_n)
        batches = make_batch(tr, offs[start:lim])
        losses = torch.empty(lim - start, device=dev)
        norms = torch.empty_like(losses)
        torch.cuda.synchronize()
        for pos in range(start, lim, 4):
            t0 = time.perf_counter()
            for j in range(pos, pos + 4):
                if j < WARMUP:
                    opt.param_groups[0]["lr"] = RATE * (j + 1) / WARMUP
                graph, static, val, grads = gcache[ds[j]]
                static.copy_(batches[j - start])
                graph.replay()
                for p, g in zip(params, grads, strict=True):
                    p.grad = g
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses[j - start].copy_(val)
                norms[j - start].copy_(norm)
                n += 1
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            if budget is not None and n >= STEPS and elapsed >= budget:
                break
        ls = losses[: n - start].cpu()
        ns = norms[: n - start].cpu()
        if not torch.isfinite(ls).all() or not torch.isfinite(ns).all():
            raise FloatingPointError((arm, start, n))
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
        history.append(
            dict(
                updates=n,
                seconds=elapsed,
                mean_ce=ls.double().mean().item(),
                mean_preclip_norm=ns.double().mean().item(),
                max_preclip_norm=ns.max().item(),
                clipped=int((ns > 1).sum()),
                learning_rate=opt.param_groups[0]["lr"],
                by_depth={
                    str(r): ls[[d == r for d in ds[start:n]]].double().mean().item() for r in TRAIN
                },
            )
        )
        if n in [100, 200] or n % 500 == 0:
            log(
                arm,
                "update",
                n,
                "mean_ce",
                round(history[-1]["mean_ce"], 4),
                "seconds",
                round(elapsed, 1),
                "wall",
                round(time.perf_counter() - first, 1),
            )
        if n == STEPS:
            freeze(arm if budget is None else "trunc8_step")
        if budget is not None and n >= STEPS and elapsed >= budget:
            freeze("trunc8_time")
            break
        if n % 1000 == 0 and n < max_n:
            store(
                params_path,
                dict(
                    arm=arm,
                    seed=cfg.seed,
                    budget=budget,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    progress=(n, elapsed, history, graph_tests, peak, frozen, recoveries),
                ),
            )
    if budget is not None and "trunc8_time" not in frozen:
        raise RuntimeError("Time budget unmatched at limit")
    meta["frozen"].update(frozen)
    meta["runs"][arm] = dict(history=history, capture_checks=graph_tests)
    save(folder / "training.json", meta)


def load_frozen(cfg, meta, name):
    sd = torch.load(cfg.out / (name + ".pt"), map_location="cpu", weights_only=True)
    rec = meta["frozen"][name]
    assert state_hash(sd) == rec["state_sha256"]
    assert rec["depths"] == {str(r): rec["updates"] // 4 for r in TRAIN}
    assert rec["tokens"] == rec["updates"] * T * B
    if name != "trunc8_time":
        assert rec["updates"] == STEPS
    else:
        assert rec["seconds"] >= meta["frozen"]["reversible"]["seconds"]
    return sd


def train(cfg):
    hw = inspect_hardware(cfg.device)
    cfg.out.mkdir(exist_ok=cfg.resume, parents=True)
    meta_path = cfg.out / "training.json"
    tr = get_ids(cfg.data, "train")
    model = make(cfg.seed)
    depths, offsets = sequence(cfg.seed, tr, STEPS)
    diskhash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec = dict(
        seed=cfg.seed,
        hardware=hw,
        parameters=sum(p.numel() for p in model.parameters()),
        initial_sha256=state_hash(model.state_dict()),
        first_5000_batch_sha256=tensor_hash(offsets),
        first_5000_depth_sha256=hashlib.sha256(bytes(depths)).hexdigest(),
        anchor_every=DEPTH_INTERVAL,
        train_lengths=[T],
        batch=B,
        training_depths=list(TRAIN),
        steps=STEPS,
        dtype="FP32",
        optimizer="fused AdamW",
        betas=[0.9, 0.95],
        weight_decay=0.01,
        lr=RATE,
        warmup=WARMUP,
        clip=1.0,
        script_sha256=diskhash,
        data=read(cfg.data / "data.json"),
    )
    del model
    if meta_path.exists():
        meta = read(meta_path)
        for k, v in spec.items():
            assert meta[k] == v, k
        for key in meta["frozen"]:
            load_frozen(cfg, meta, key)
    else:
        meta = dict(**spec, frozen={}, runs={}, probes=precheck(cfg))
        save(meta_path, meta)
    for arm in ORDER:
        if arm not in meta["runs"]:
            gc.collect()
            torch.cuda.empty_cache()
            train_arm(cfg, meta, arm)
    assert set(meta["frozen"]) == set(SNAPS)
    for key in SNAPS:
        load_frozen(cfg, meta, key)
    log("TRAINING_COMPLETE", cfg.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="")
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
