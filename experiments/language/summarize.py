"""Verify frozen snapshots and per-token losses and regenerate the result tables."""

import argparse
import csv
import hashlib
from pathlib import Path
import math
import torch
from pilot import (
    T,
    B,
    TRAIN,
    TEST,
    STEPS,
    SNAPS,
    read,
    make,
    sequence,
    state_hash,
    tensor_hash,
    load_frozen,
)
from score import check_budgets, digest_file


def write(folder, stem, rows):
    with (folder / (stem + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 12) if isinstance(v, float) else v for k, v in r.items()})


def summary(t):
    gain = t.double().mean().item()
    # 64 contiguous 2,048-target groups for a description of variation across text.
    grouped = t.double().reshape(64, 2048).mean(1)
    return dict(
        gain_nats_per_token=gain,
        ppl_reduction_pct=100 * (1 - math.exp(-gain)),
        groups_with_positive_gain=int((grouped > 0).sum()),
        groups=64,
        median_group_nats=float(torch.quantile(grouped, 0.5)),
        group_nats_p10=float(torch.quantile(grouped, 0.1)),
        group_nats_p90=float(torch.quantile(grouped, 0.9)),
    )


def summarize(root, dirs, check_weights):
    if not __debug__:
        raise RuntimeError("Run without Python -O to enable verification")
    all_scores = []
    gains = []
    comparisons = []
    checks = []
    logs = []
    setup = read(root / "receipts" / "data.json")
    for which in dirs:
        folder = root / which
        meta = read(folder / "training.json")
        report = read(folder / "scores.json")
        assert meta["data"] == setup and meta["data"]["heldout"]["sha256"] == report["data_sha256"]
        assert meta["script_sha256"] == digest_file(Path(__file__).parent / "pilot.py")
        assert report["score_sha256"] == digest_file(Path(__file__).parent / "score.py")
        assert report["targets"] == 131072 and report["depths"] == list(TEST) and report["context"] == T
        seed = report["seed"]
        assert meta["seed"] == seed and report["hwspec"]["device"] == meta["hardware"]["device"]
        group = dict(run_id=which, device=meta["hardware"]["device"], seed=seed)
        check_budgets(meta)
        model = make(seed)
        assert state_hash(model.state_dict()) == meta["initial_sha256"]
        assert sum(p.numel() for p in model.parameters()) == meta["parameters"] == 8357376
        ds, offs = sequence(seed, range(setup["train"]["ids"]), STEPS)

        assert hashlib.sha256(bytes(ds)).hexdigest() == meta["first_5000_depth_sha256"]
        assert tensor_hash(offs) == meta["first_5000_batch_sha256"]
        for arm, run in meta["runs"].items():
            for row in run["history"]:
                logs.append(
                    dict(
                        **group,
                        method=arm,
                        update=row["updates"],
                        seconds=row["seconds"],
                        train_nll=row["mean_ce"],
                        mean_grad_norm=row["mean_preclip_norm"],
                        clipped_steps=row["clipped"],
                        **{f"train_nll_r{r}": row["by_depth"][str(r)] for r in TRAIN},
                    )
                )
            for rec in run["capture_checks"]:
                assert max(rec["errors"]) <= 1e-5
        data = {}
        for arm in SNAPS:
            stats = meta["frozen"][arm]
            if check_weights:
                cfg = argparse.Namespace(out=folder)
                model.load_state_dict(load_frozen(cfg, meta, arm), strict=True)
            assert stats["updates"] % 4 == 0
            assert stats["depths"] == {str(r): stats["updates"] // 4 for r in TRAIN}
            assert stats["tokens"] == B * T * stats["updates"]
            rec = report["methods"][arm]
            assert stats["state_sha256"] == rec["model_sha256"]
            x = torch.load(folder / (arm + "_nll.pt"), map_location="cpu", weights_only=True)
            assert x.shape == (5, 1024, 128) and tensor_hash(x) == rec["nll_sha256"]
            assert torch.isfinite(x).all() and x.min() >= 0
            assert max(rec["tap_max_errors"].values()) <= 1e-5
            data[arm] = x.double()
            for probe in rec["probes"]:
                checks.append(
                    dict(
                        **group,
                        checkpoint=arm,
                        loops=probe["loops"],
                        max_hidden_error=probe["max_hidden_error"],
                        ce_abs=probe["ce_abs"],
                        relative_l2=probe["relative_l2"],
                        cosine=probe["cosine"],
                    )
                )
            for n, (r, z) in enumerate(zip(TEST, rec["metrics"], strict=True)):
                ce = x[n].double().mean().item()
                ppl = math.exp(ce)
                assert (
                    z["loops"] == r
                    and abs(ce - z["nll_nats"]) < 1e-10
                    and math.isclose(ppl, z["ppl"], rel_tol=1e-11)
                )
                all_scores.append(
                    dict(
                        **group,
                        method=arm,
                        updates=stats["updates"],
                        training_tokens=stats["tokens"],
                        timed_s=stats["seconds"],
                        peak_graphs_MiB=stats["peak_MiB"],
                        loops=r,
                        nll=ce,
                        perplexity=ppl,
                    )
                )
            for start in (8, 64):
                contrast = data[arm][TEST.index(start)] - data[arm][-1]
                gains.append(
                    dict(**group, method=arm, from_loops=start, to_loops=128, **summary(contrast))
                )
            print(
                which,
                arm,
                stats["updates"],
                round(stats["seconds"], 2),
                "s",
                *[round(v["ppl"], 3) for v in rec["metrics"]],
            )
        for control in SNAPS[1:]:
            # Positive means lower NLL with RevMomLoop. For the last row it means a larger gain.
            advantage = data[control] - data["reversible"]
            for i, label in enumerate([str(r) for r in TEST] + ["gain_64_to_128"]):
                v = advantage[i] if i < len(TEST) else advantage[-1] - advantage[-2]
                s = summary(v)
                comparisons.append(
                    dict(
                        **group,
                        control=control,
                        at_loops=label,
                        advantage_nats_per_token=s["gain_nats_per_token"],
                        groups_positive=s["groups_with_positive_gain"],
                        groups=64,
                        p10=s["group_nats_p10"],
                        median=s["median_group_nats"],
                        p90=s["group_nats_p90"],
                    )
                )
    out = root / "tables"
    out.mkdir(exist_ok=True)
    write(out, "scores", all_scores)
    write(out, "depth_gains", gains)
    write(out, "comparisons", comparisons)
    write(out, "training", logs)
    write(out, "gradient_probes", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--runs", nargs="+", default=None)
    p.add_argument("--check-weights", action="store_true")
    cfg = p.parse_args()
    torch.set_num_threads(2)
    dirs = cfg.runs or [d for d in ("v100", "v100b", "rtx") if (cfg.root / d / "scores.json").is_file()]
    if not dirs:
        p.error("Specify --runs with the paths of completed runs under --root")
    summarize(cfg.root, dirs, cfg.check_weights)
