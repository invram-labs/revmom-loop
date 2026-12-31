"""Derive all tables from verified training records and paired test hits."""

import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from evaluate import load_scores
from reproduce_s3 import TEST, LENGTHS, streams
from verify import SEEDS, SCHEDULES, N, TEST_SEED, ARMS, audit, checked_log, inspect_pair

POSITIONS = LENGTHS + (128,)


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(
            [
                {
                    k: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
                    for k, v in d.items()
                }
                for d in rows
            ]
        )


def summarize_budget(sc, seed, arm, rec):
    v = rec["arms"][arm]
    rows = checked_log(sc, rec, arm)
    gate = [r for r in rows if r["length"] == 32 and (r["validation_at_64"] or 0) >= 0.9]
    chk = [r for r in rows if r["length"] == 64 and r["validation_at_64"] is not None]
    trailing = chk[-5:]
    v64 = [100 * r["validation_at_64"] for r in trailing]
    v32 = [100 * r["validation_pos32"] for r in trailing if r.get("validation_pos32") is not None]
    return dict(
        schedule=sc,
        seed=seed,
        arm=arm,
        updates=v["updates"],
        timed_s=v["train_seconds"],
        seconds_minus_full=v["train_seconds"] - rec["arms"]["full"]["train_seconds"],
        operations_seen=v["tokens"],
        last_training_length=v["train_length"],
        promotion_after_update=gate[0]["update"] if gate else None,
        updates_at_length64=sum(
            r["update"] - (rows[i - 1]["update"] if i else 0)
            for i, r in enumerate(rows)
            if r["length"] == 64
        ),
        final_rate=v.get("final_lr", 0.0015),
        peak_allocated_MiB=v["peak_allocated_MiB"],
        val64_n_checks=len(chk),
        val64_n_pass=sum(r["validation_at_64"] >= 0.9 for r in chk),
        last_checks=len(trailing),
        last_checks_through_update=trailing[-1]["update"] if trailing else None,
        last_checks_n_pass=sum(val >= 90 for val in v64),
        last_checks_min_p64=min(v64, default=None),
        last_checks_min_p32=min(v32, default=None),
        last_val_p64=v64[-1] if v64 else None,
        last_val_p32=v32[-1] if v32 else None,
        restored_updates=" ".join(str(k) for k in v.get("recovery_steps", [])),
    )


def compute(root):
    logs = audit(root)
    test_hash = hashlib.sha256(
        b"".join(t.numpy().tobytes() for t in streams(N, 128, TEST_SEED))
    ).hexdigest()
    summary, positions, pairs, budgets, parity, training = [], [], [], [], [], []
    for seed in SEEDS:
        scores = {}
        paired = inspect_pair(logs["baseline", seed], logs["rerun", seed])
        for sc in SCHEDULES:
            d = logs[sc, seed]
            hits, record = load_scores(root / "scores" / sc, seed, d)
            assert record["test_sha256"] == test_hash and record["schedule"] == sc
            assert [v["depth"] for v in record["parity"]] == [8, 64, 128]
            for v in record["parity"]:
                parity.append(dict(schedule=sc, seed=seed, **v))
            for mode in ["full", "trunc"]:
                for t in d[mode + "_log"]:
                    if t["validation_at_64"] is None:
                        continue
                    p32 = t.get("validation_pos32")
                    if t["length"] == 32:
                        p32 = t["validation_at_64"]
                    training.append(
                        dict(
                            schedule=sc,
                            seed=seed,
                            method=mode,
                            update=t["update"],
                            operations=t["length"],
                            learning_rate=t.get("lr", 0.0015),
                            validation_loops=64,
                            validation_last_pct=100 * t["validation_at_64"],
                            validation_p32_pct=None if p32 is None else 100 * p32,
                            logged_values_match_through=paired[mode],
                        )
                    )
            for a in ARMS:
                scores[sc, a] = hits[a][:, :, np.array(POSITIONS) - 1].astype(np.int16)
                budgets.append(summarize_budget(sc, seed, a, d))
                for depth, row in zip(TEST, hits[a].mean(1)):
                    h = int(np.cumprod(row >= 0.9).sum())
                    assert np.all(row[:h] >= 0.9) and (h == 128 or row[h] < 0.9)
                    base = dict(schedule=sc, seed=seed, arm=a, loops=depth, h90=h)
                    summary.append(
                        dict(
                            **base,
                            **{f"p{k}_pct": 100 * row[k - 1] for k in POSITIONS},
                            exploratory_mean_p65_to_128_pct=100 * row[64:].mean(),
                            exploratory_all_first64_correct_pct=100
                            * hits[a][TEST.index(depth), :, :64].all(axis=-1).mean(),
                        )
                    )
                    positions.append(
                        dict(**base, **{f"p{k}_pct": 100 * v for k, v in enumerate(row, 1)})
                    )

        def compare(name, sc, arm, depth, delta):
            assert delta.shape == (N, len(POSITIONS))
            for op, col in zip(POSITIONS, delta.T):
                pairs.append(
                    dict(
                        seed=seed,
                        comparison=name,
                        schedule=sc,
                        arm=arm,
                        loops=depth,
                        operation=op,
                        delta_pp=100 * col.mean(),
                        paired_test_se_pp=100 * col.std(ddof=1) / np.sqrt(N),
                        n_improved=(col > 0).sum(),
                        n_worsened=(col < 0).sum(),
                        n_unchanged=(col == 0).sum(),
                    )
                )

        for sc in SCHEDULES:
            for a in ARMS:
                mat = scores[sc, a]
                compare("R128_minus_R64", sc, a, "128-64", mat[-1] - mat[-2])
                compare("R128_minus_R8", sc, a, "128-8", mat[-1] - mat[0])
                if a != "full":
                    diff = scores[sc, "full"] - mat
                    for r, row in zip(TEST, diff):
                        compare("full_minus_control", sc, a, r, row)
                    compare("extra_loop_gain_full_minus_control", sc, a, "128-64", diff[-1] - diff[-2])
        for a in ARMS:
            diff = scores["rerun", a] - scores["baseline", a]
            for r, row in zip(TEST, diff):
                compare("rerun_minus_baseline", "both", a, r, row)
    means = []
    for sc in SCHEDULES:
        for a in ARMS:
            for r in TEST:
                rows = [x for x in summary if x["schedule"] == sc and x["arm"] == a and x["loops"] == r]
                assert [x["seed"] for x in rows] == list(SEEDS)
                metrics = (
                    ["h90"]
                    + [f"p{k}_pct" for k in POSITIONS]
                    + ["exploratory_mean_p65_to_128_pct", "exploratory_all_first64_correct_pct"]
                )
                means.append(
                    dict(
                        schedule=sc,
                        arm=a,
                        loops=r,
                        **{k: np.mean([x[k] for x in rows]) for k in metrics},
                        h90_by_seed=" / ".join(str(x["h90"]) for x in rows),
                        n_seeds_h90_ge64=sum(x["h90"] >= 64 for x in rows),
                    )
                )
    out = root / "tables"
    out.mkdir(exist_ok=True)
    for key, rows in dict(
        by_seed=summary,
        means=means,
        all_positions=positions,
        paired=pairs,
        budgets=budgets,
        training=training,
        gradient_checks=parity,
    ).items():
        write(out / (key + ".csv"), rows)
    print("Mean H90, P32, P64, P128, then H90 by seed")
    for row in means:
        if row["loops"] in (8, 64, 128):
            print(
                row["schedule"],
                row["arm"],
                row["loops"],
                *(round(row[k], 2) for k in ("h90", "p32_pct", "p64_pct", "p128_pct")),
                row["h90_by_seed"],
            )
    print("Largest relative gradient error", max(x["relative_gradient_error"] for x in parity))
    print("Smallest cosine", min(x["cosine"] for x in parity))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    cfg = p.parse_args()
    torch.set_num_threads(2)
    compute(cfg.root)
