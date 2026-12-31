"""Short counterfactual replays. All branches begin from one saved AdamW state."""

import argparse
import gc
import json
import hashlib
import time
from pathlib import Path

import torch
from audit import load_fork, pair, gradient
from prefix import optimizer
from reproduce_s3 import TRAIN, B, Engine, batch_group, digest, snapshot, streams, accuracy, save

ARMS = {
    "rev": ("full", 0.0015),
    "autograd": ("reference", 0.0015),
    "rev_low": ("full", 0.00015),
    "autograd_low": ("reference", 0.00015),
    "rev_graph": ("full", 0.0015),
    "rev_graph_low": ("full", 0.00015),
}


def scores(m, data, length=64):
    acc = accuracy(m, data, length, TRAIN).double().mean(1)
    return {
        str(r): {
            **{str(j): a[j - 1].item() * 100 for j in (1, 4, 8, 16, 32, 64) if j <= length},
            "first32_avg": a[:32].mean().item() * 100,
            "h90": int((a >= 0.9).int().cumprod(0).sum()),
        }
        for r, a in zip(TRAIN, acc)
    }


def tape(seed, n, steps):
    h = hashlib.sha256()
    for block in range(n // 100, (n + steps) // 100):
        (ids, labels), ds = batch_group(seed, block)
        h.update(ids.cpu().numpy().tobytes())
        h.update(labels.cpu().numpy().tobytes())
        h.update(bytes(ds))
        yield ids, labels, ds, h.hexdigest()


def run(root, name, steps=200):
    method, lr = ARMS[name]
    dest = root / (name + ".json")
    fork, m = load_fork(root)
    opt = optimizer(m)
    opt.load_state_dict(fork["optimizer"])
    assert opt.param_groups[0]["lr"] == 0.0015
    opt.param_groups[0]["lr"] = lr
    base = fork["step"]
    seed = fork["seed"]
    info = json.loads((root / "prefix.json").read_text())
    assert digest(snapshot(m)) == info["model_sha256"]
    dev = tuple(v.cuda() for v in streams(1024, 64, info["validation_seed"]))
    fresh = tuple(v.cuda() for v in streams(1024, 64, 82299431))
    graphs = name.startswith("rev_graph")
    eng = Engine(m, method, graphs)
    out = dict(
        arm=name,
        method=method,
        lr=lr,
        base=base,
        seed=seed,
        steps=steps,
        device=torch.cuda.get_device_name(),
        start_sha256=info["model_sha256"],
        fresh_seed=82299431,
        validation_seed=info["validation_seed"],
        history=[],
        evaluation=[],
        checks=[],
        eager=not graphs,
        graph_probes=[],
        elapsed_update_seconds=0.0,
    )
    (xp, yp), _ = batch_group(seed, base // 100)
    begin = time.perf_counter()

    def measure(t):
        d = {"step": t, "at64": scores(m, dev)}
        if t in (0, 100, steps):
            d["at32"] = scores(m, dev, 32)
        if t in (0, steps):
            d["fresh"] = scores(m, fresh)
        out["evaluation"].append(d)
        row = d["at64"]["64"]
        print(
            name,
            t,
            "position32/64",
            round(row["32"], 2),
            round(row["64"], 2),
            "first32",
            round(row["first32_avg"], 2),
            "H90",
            row["h90"],
            "elapsed",
            round(time.perf_counter() - begin, 2),
            flush=True,
        )
        if t == 0:
            assert d["at32"]["64"]["32"] == 100 * info["history"][-1]["validation_at_64"]
        if t > 0 and t % 100 == 0:
            probe, _ = pair(m, xp[:B], yp[:B], 64)
            out["checks"].append(dict(step=t, **probe))
        save(out, dest)

    measure(0)
    progress = 0
    for x, y, ds, batch_sha in tape(seed, base, steps):
        if graphs:
            eng.prepare(64, x, y)
            out["graph_checks"] = eng.checks
        for j in range(0, 100, 20):
            stats = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for k in range(j, j + 20):
                progress += 1
                i = slice(B * k, B * (k + 1))
                probe = graphs and (progress <= 8 or progress % 20 == 0)
                if probe:
                    _, eager_loss, eager_grad = gradient(m, x[i], y[i], ds[k], "full")
                loss, norm = eng.update(x[i, :64], y[i, :64], ds[k], opt, base + progress)
                if probe:
                    # Clipping preserves direction. Compare actual executed gradients after the step.
                    actual = torch.cat([p.grad.detach().flatten() for p in m.parameters()]).double()
                    expected = eager_grad * min(1.0, 1.0 / (float(norm) + 1e-6))
                    out["graph_probes"].append(
                        dict(
                            step=progress,
                            depth=ds[k],
                            loss_diff=abs(loss.item() - eager_loss),
                            clipped_grad_relative_error=(
                                (actual - expected).norm() / expected.norm().clamp_min(1e-20)
                            ).item(),
                            cosine=torch.nn.functional.cosine_similarity(actual, expected, dim=0).item(),
                        )
                    )
                stats.append((progress, ds[k], loss.clone() if graphs else loss, norm))
            torch.cuda.synchronize()
            out["elapsed_update_seconds"] += time.perf_counter() - start
            out["training_peak_MiB"] = max(
                out.get("training_peak_MiB", 0.0), torch.cuda.max_memory_allocated() / 2**20
            )
            out["history"].extend(
                dict(step=t, depth=r, loss=ls.item(), preclip_norm=g.item()) for t, r, ls, g in stats
            )
            measure(progress)
    out["batch_sha256"] = batch_sha
    out["end_sha256"] = digest(snapshot(m))
    out["complete"] = True
    if name in ("rev", "rev_graph"):
        out["original_checks"] = [
            dict(
                update=base + t,
                loss_matches=row["loss"] == out["history"][t - 1]["loss"],
                norm_matches=row["grad_norm"] == out["history"][t - 1]["preclip_norm"],
                validation_matches=None
                if not row["validation_at_64"]
                else row["validation_at_64"] * 100 == out["evaluation"][t // 20]["at64"]["64"]["64"],
            )
            for row in info["next_rows"]
            for t in [row["update"] - base]
            if 0 < t <= steps
        ]
        print("Exact agreement with original run", out["original_checks"], flush=True)
    save(out, dest)
    torch.save(snapshot(m), root / (name + ".pt"))
    print(
        "Finished",
        name,
        round(out["elapsed_update_seconds"], 2),
        "seconds of updates",
        round(out["training_peak_MiB"], 2),
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data"))
    p.add_argument("--arms", choices=list(ARMS), nargs="+", default=list(ARMS))
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in args.arms:
            gc.collect()
            torch.cuda.empty_cache()
            run(args.folder, arm)
